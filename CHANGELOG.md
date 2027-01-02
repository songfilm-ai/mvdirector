# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project follows [Semantic Versioning](https://semver.org/). From `1.0.0` on, a breaking change to the public API (the `mvd` CLI, `mvdirector.api`, `project.yaml`, or the manifest schema) needs a new major version.

## [Unreleased]

## [2.21.0] - 2027-01-02

Minor release: two new typed motion facts, `MotionFacts.actor_contact` and `MotionFacts.state_change`, so hosts can lint physical contact and mid-shot state changes from typed manifest fields instead of prose word lists (SF-222). The shot-writing and rewrite prompts ask for them, and glitch-guard rewrites now stamp facts against the cleaned prose.

### Added

- **`MotionFacts.actor_contact` and `MotionFacts.state_change`** (#347, SF-222): optional booleans on `ShotSpec.motion_facts`. `actor_contact` means two or more characters make physical contact in one take (hugging, grabbing, handoffs, spilling onto another person). `state_change` means a visible mid-shot physical change such as a spill, a shatter, or a garment put on or taken off. The tolerant LLM reply model (`MotionFactsReply`) accepts them the same way as the other facts, and they are stamped with `prose_hash` and ignored once the prose changes. No mvdirector guard reads them yet; they exist for host-side shot lint.
- **Prompt instructions for the new facts** (#347, SF-222): `SHOTS_SYSTEM` hard rule 8 asks for truthful `motion_facts` including `actor_contact` and `state_change` (576 → 579 words; `BIBLE_SYSTEM` is unchanged at 593), and so does the closing instruction of `VISUAL_SHOTS_SYSTEM` (233 → 236 words). The retry rewrite and clean-slate rewrite prompts and the glitch-guard rewrite prompt list both fields. The glitch-guard prompt also now lists `liquid_or_multi_stage`, `static_prop_moves`, `doorway_parallax` and `mood_mismatch`, which it previously left out.

### Fixed

- **Glitch-guard fact stamping order** (#347, SF-222): `rewrite_flagged_shots` applied the rewritten prose with `update_shot_spec` only after stamping the reported `motion_facts` against the raw reply text. When validation cleaned or bounded that prose, the stamp no longer matched and the facts were treated as stale. It now updates the spec first and stamps the facts against the stored `still_scene` / `motion_action`.
- **Prose fingerprint with lone surrogates** (#347, SF-222): `shot_prose_fingerprint` encodes with `errors="replace"`, so prose holding an unpaired UTF-16 surrogate gets a fingerprint instead of raising `UnicodeEncodeError`.

### Compatibility

- `MotionFacts` forbids unknown keys, so mvdirector 2.20.1 and older reject a manifest in which `actor_contact` or `state_change` is set (`extra_forbidden`). Unset values are left out of the saved manifest, so manifests without them still load on older versions. Upgrade every reader before a writer on 2.21.0 records the new facts.
- `schemas/manifest.schema.json` is regenerated with both fields. `MANIFEST_SCHEMA_VERSION` stays 2.

## [2.20.1] - 2027-01-02

Patch release: a deterministic ReDoS linearity check replaces a flaky wall-clock timing test, and two quadratic-time prose scrubs in the prompt renderer become linear (SF-214). There are no API, configuration or manifest changes, and compiled prompts are unchanged.

### Fixed

- **Deterministic ReDoS linearity check** (#346, SF-214): `tests/test_cut2_one_way_spec.py` no longer compares wall-clock timings (`time.perf_counter()` ratios), which failed intermittently on loaded CI runners. It now audits the parsed regex AST of every pattern used by `_scrub_prose_framing` and `_scrub_prose_body_crops`, rejecting nested unbounded quantifiers, alternations or backreferences inside unbounded repeats, adjacent overlapping unbounded quantifiers, wildcards inside repeating groups and deep bounded-repeat nesting. Self-tests prove that classic catastrophic patterns such as `(a+)+$` are caught. The functional checks on long adversarial inputs (exact prose preservation, framing removal, idempotence) are kept.
- **Space-before-punctuation scrub in `_scrub_prose_body_crops`** (#346, SF-214): the whitespace-before-punctuation cleanup (`\s+([,.;!?])`) was retried from every position inside a long whitespace run not followed by punctuation, taking O(n²) time. It now starts only at the beginning of a run (`(?<!\s)\s+([,.;!?])`), so it is O(n), with identical output.
- **Possessive guard in `_scrub_prose_framing`** (#346, SF-214): the check that keeps possessive anatomy ("His head and shoulders …") at a framing-lead match re-scanned the whole prefix of the prompt on every match, taking O(n²) time on prompts with many framing leads. It now looks at a bounded window just before the match, with identical output.

## [2.20.0] - 2027-01-02

Minor release: bounded Mix Mode mux disk footprint with ENOSPC recovery (SF-176); per-clip Mix Mode motion, camera moves and populated lighting/palette (SF-171); solo close-up cast hygiene, affirmative prompt templates, `POSE_MISMATCH` escalation and rhythmic lip-sync direction (SF-29); typed `inhabited_background` for populated venues (SF-111); upload style-domain checks and post-paste reference QC provenance (SF-135); and prompt-repair fixes for dotted abbreviations and framing seams (SF-170).

### Added

- **Mix assembly disk hooks** (#336, SF-176): `api.assemble()` and `mix_assemble.assemble_mix()` accept `reclaim_disk` (a callback given the bytes still needed, called when free space is tight) and `prune_segments_after_mux` (delete this run's rendered chapter segments and their stamps after a successful mux). Both are off by default, and only Mix Mode uses them. `mix_assemble.estimate_mix_output_bytes()`, `check_mix_mux_disk_space()` and `MixDiskSpacePlan` expose the pre-flight estimate.
- **Inhabited backgrounds** (#342, SF-111): `SetDesign.inhabited_background` marks a public or communal set whose non-close-up narrative and establishing shots hold soft-focus anonymous background figures. `ShotSpec.inhabited_background` overrides it per shot (`false` stages solitude).
  - The Visual Bible and shot-direction prompts fill both flags. Resolution (`resolver.resolve_inhabited_background`) suppresses extras on Mix Mode, `lipsync`, close-ups and tight inserts, hands-only inserts, uninhabited B-roll, over-the-shoulder shots, receding rear crowds and `expected_extra_faces: false`, and records a `ClampRecord` (`inhabited_background_requires_open_non_lipsync_shot`) when an explicit shot request is clamped.
  - Still prompts get an affirmative shallow-depth-of-field `inhabited_background` clause. Vision QC accepts the soft-focus figures but still fails a cloned hero or an intruding foreground head (`subject_count`). Deterministic extra-face and B-roll `no_people` face checks are skipped for these shots.
  - Only planner-written prose uses the set default, so user prompt overrides and retry rewrites never gain extras.
- **Upload style-domain check** (#339, SF-135): `api.check_upload_style_domain_mismatch(project, photos, *, style_texts=None, is_realistic_style=None, min_confidence=0.65, llm_client=None)` and `api.classify_source_portrait_medium(project, photos)` classify uploaded portraits as `photorealistic`, `stylized` or `unknown` (`PortraitMedium`) and compare them with the project's realism target (`is_realistic_visual_style`).
  - It returns `UploadStyleDomainCheckResult`. A confident mismatch sets `mismatch_detected`, `recommendation: restyle_all_angles` and a `warning`. Matching real photos on a realistic project give `preserve_original`.
  - Multi-photo uploads are classified one photo at a time, so a mixed real/stylized set is flagged. The check works before `mvd plan` (from `style_texts` or `is_realistic_style`). It fails open (`skipped`, `skip_reason`) when Vision QC is disabled or unavailable, and fails closed (`ConfigError`) on symlinked, corrupt or invalid photos.
  - `api.seed_reference_from_photos(..., check_upload_domain=True, llm_client=None)` runs it and returns it as `SeedReferenceResult.domain_check`.
- **Post-paste reference QC provenance** (#339, SF-135): `api.mark_reference_sheet_panels_replaced()` records panels replaced verbatim after candidate Vision QC in the sheet's `<image>.qc.json`. It sets `passed: false`, `panels_replaced_post_audit`, `replaced_panels`, `pre_replacement_passed` / `pre_replacement_score(s)` and `post_composition_audit` (`unverified`, `passed`, `warning`, `skipped`), and refuses to mark `passed` without a verdict.
  - `api.audit_post_composition_reference_sheet(project, image, replaced_panels, ...)` runs one non-retrying cross-panel consistency check on the recomposed sheet and returns `ReferenceSheetPostCompositionResult`. It fails open to `skipped`.
  - `api.read_reference_sheet_qc_sidecar()` reads the sidecar safely.
- **Lip-sync tempo** (#337, SF-29 Item 3): `VocalDynamics.tempo_bpm` persists the track tempo during planning. Upbeat `lipsync` motion prompts get a `vocal_rhythm` clause (open-eyed, grounded, beat-locked upper-body rhythm) at 105+ BPM with intensity `>= 0.45`, or 118+ BPM with intensity `>= 0.35`. Other non-intimate singing shots whose motion facts say the head and body stay still get a "living upper-body poise" cue. Intimate-tier shots get neither.
- **Mix per-clip motion** (#341, SF-171): the Mix theme reply takes `clip_motion_prompts` and `clip_camera_moves`, so each loop clip gets its own `motion_prompt` and typed `ShotSpec.camera_move`, aligned to its framing slot and chapter energy. Repeated motion within a chapter is deduplicated. `living_scene` stays `static`.

### Changed

- **`POSE_MISMATCH` escalation** (#337, SF-29 Item 2): after two consecutive evaluated still attempts fail with the typed `DefectTag.POSE_MISMATCH`, `ShotRunner` escalates to an unvisited, policy-allowed image profile (accepting `reference_image` on singer shots, and `reference_image_2` on multi-cast ones) when no `retry.profile_escalations` rule matches. Without one, the retry ladder uses a pose-restaging `repair_still` (once per cycle, when in-place repair is possible), or else a structural `rewrite_prompt` (at most two per cycle). Pose-mismatch rewrites are told to use concrete dynamic pose verbs.
- **Solo close-up cast hygiene** (#337, SF-29 Item 1): on solo singer `close_up` stills, clauses that name only an uncast `manifest.characters` member (by name or role alias) are dropped from the still prompt. Names match only when capitalized, so "rose petals" survives a character named Rose. Multi-cast, OTS, `expected_extra_faces` and `background_crowd_receding` shots are untouched. Vision QC adds a solo cast-parity rule that hard-fails an unrequested blurred foreground head, extra shoulder or cloned figure (`subject_count`), checking only frames 2..N on approved-Frame-1 video.
- **Affirmative prompt templates** (#337, SF-29 Item 2): built-in still and plate wording no longer emits negative nouns. `no extras` / `no duplicates/extras` becomes `sole figures in frame`, `dry weather, no rain or wet surfaces` becomes `dry weather with crisp dry surfaces`, composited screen/mirror/sign clauses describe a uniform blank surface, and prop sheets say `Isolated standalone object centered on a clean plain neutral studio backdrop`. **Stills compiled from existing manifests change wording without re-planning.**
- **Planner and retry system prompts** (#337, #342, #341): `SHOTS_SYSTEM`, `REWRITE_SYSTEM` and `REWRITE_CLEAN_SLATE_SYSTEM` require affirmative visual prose, concrete pose verbs on `POSE_MISMATCH`, and open-eyed grounded upper-body rhythm instead of "composed stillness" on vocal close-ups (the `glitch_guard` rewrite guidance matches). `SHOTS_SYSTEM` also keeps seated close-up hands off chair backrests and grounds non-vocal figures in physical action. `BIBLE_SYSTEM` and `SHOTS_SYSTEM` stay under 600 words. **Re-planning produces different shot prose.**
- **Mix Mode planning** (#341, SF-171): `MIX_THEMES_SYSTEM` no longer asks for transitions that flow from the previous chapter, and forbids mentioning other chapters' locations or objects in clip or motion prompts. Each chapter `SetDesign.lighting` is now filled in, and `VisualBible.palette` / `lighting` carry a short deduplicated summary of the chapters. Mix plate prompts use their own chapter's palette instead of the mix-wide one. **Re-planning a Mix project changes clip motion prompts and camera moves, which changes its clips.**

### Fixed

- **Mix mux disk footprint** (#336, SF-176): before the final mux, free space is checked against the estimated output (chapter segments plus 320 kbps AAC plus 2% container overhead). With at least 2.5× headroom the mux uses `+faststart`. Between 1.15× and 2.5× it calls `reclaim_disk` if given, and if space is still tight, writes a single-pass MP4 without `+faststart`, avoiding the second full rewrite. Below 1.15× it raises `MediaToolError` before `ffmpeg` starts, leaving no partial files.
- **Mid-mux ENOSPC** (#336, SF-176): a `+faststart` mux that runs out of space (`errno` 28, "No space left on device" or FFmpeg error -28, including chained causes) removes the partial output, calls `reclaim_disk` if given and retries once in single-pass mode instead of failing with a generic error.
- **Orphan `.part.mp4` cleanup** (#336, SF-176): stale mux parts from crashed runs are removed. Parts owned by a live process are never touched, and parts from another (dead) process or legacy unowned parts are only removed after 10 minutes without a write. This protects muxes running in other containers on a shared volume.
- **Stale reference QC badges** (#339, SF-135): `lock_reference` copies an audited candidate's `.qc.json` to the locked sheet only for a plain sheet split. Single portraits, custom panel crops and unaudited images clear any stale `passed: true` sidecar, as do direct photo seeds (`seed_from_photos`). Legacy `<stem>.qc.json` sidecars are cleaned up.
- **Dotted abbreviations in prompt repair** (#340, SF-170): `4 a.m.`, `a.k.a.`, `e.g.`, `U.S.A.` and `St.` no longer trigger `dangling_article`, `broken_scrubber_grammar` or `orphaned_prepositional_fragment` lint errors, and Pass A/B repair no longer mangles them (`4 a.m.` → `4.m.`).
- **Framing-of seams** (#340, SF-170): stripping framing terms from `still_scene` removes the whole noun phrase, with its leading modifiers and `of` linker, so "Sweeping wide shot of the harbor" becomes "The harbor" instead of leaving an orphaned "Sweeping … of" seam.
- **Cross-chapter leaks in Mix motion prompts** (#341, SF-171): clips no longer repeat one chapter-wide motion prompt and a hard-coded `slow_push_in`, and no longer describe the previous chapter's locations.

### Compatibility

- `schemas/manifest.schema.json` is regenerated for `SetDesign.inhabited_background`, `ShotSpec.inhabited_background` and `VocalDynamics.tempo_bpm`. All are optional and omitted when unset, and existing manifests load unchanged. `tempo_bpm` is filled on the next `mvd plan`.
- No new `project.yaml` keys, CLI flags or MCP parameters. The new `api` functions and keyword arguments are additive and default to the previous behaviour.
- Existing manifests compile slightly different still prompts (affirmative templates, solo close-up cast stripping) and stricter solo cast-parity Vision QC, without re-planning. Re-planning changes shot prose, populates `inhabited_background`, and for Mix projects, per-clip motion and camera moves.
- Consecutive `POSE_MISMATCH` stills can now switch to another eligible image profile even without `retry.profile_escalations` rules.

## [2.19.0] - 2027-01-01

Minor release: Mix Mode `visual_pacing` modes and an 8 s default loop clip (SF-178); compact, typed character prompts for reference-conditioned shots (SF-131); style-aware turnarounds, A/B candidate variety and explicit sheet layouts (SF-134, SF-133, SF-146); new deterministic QC for full-bleed borders and mid-clip dissolves (SF-120, SF-29); and lip-sync staging, vocal-effort and Vision QC direction-beat refinements (SF-128, SF-145, SF-28, SF-127).

### Added

- **Mix Mode `visual_pacing`** (#338, SF-178): `mix.visual_pacing` is `visual_acts`, `living_scene`, `unified_pool` or `per_track`.
  - `visual_acts` groups mixes of 6+ tracks into 3–4 contiguous Acts (`planning.mix_planner.compute_visual_act_groups`) that share a world and palette. Each chapter cycles a deterministically shuffled pool of its Act's clips, anchored on its own lead clip and capped at 15, with a cooldown against the previous chapter. Mixes of 5 tracks or fewer keep one chapter per Act.
  - `living_scene` plans one locked-camera ambient loop per track (`clips_per_segment` is forced to 1, `loop_blend` to `smoothstep`, camera-travel motion is scrubbed).
  - `unified_pool` shuffles clips across the whole mix with the same adjacent-chapter cooldown.
  - `per_track` is the previous behaviour.
  - Pooling runs over manifest-declared shot ids, so remote workers rendering one chapter compute the same clip order and stamp as the host. The pacing mode and effective loop blend are part of each chapter segment stamp, so switching modes re-renders chapters on CPU without regenerating clips.
- **Full-bleed border QC (`edge_border`)** (#330, SF-120): a deterministic NumPy/PIL still check (`qc/borders.py`) for letterbox/pillarbox bars, uniform perimeter frames, rounded-corner masks, film-edge sprocket strips and chromatic edge bars. It is configured with `qc.image.edge_border_check` (default `true`) and `qc.image.edge_border_hard` (default `false`: advisory, weight 0). It is skipped when `video.letterbox_aspect` is set or the new typed `ShotSpec.framing_device` is true. Border-only hard failures route to `repair_still` with a full-bleed edge-extension instruction.
- **Mid-clip dissolve QC (`temporal_dissolve`)** (#329, SF-29 Item 4): a deterministic multi-window detector for crossfades, dip-to-black/white soft cuts and gradual scene morphs inside single-take clips, robust to pans, zooms and lighting changes. It is a hard check on shots without `allow_cuts`, and configured with `qc.video.dissolve_detection_enabled` (default `true`) and `qc.video.dissolve_struct_sim_max` (default `0.45`).
- **Explicit reference-sheet layouts** (#327, SF-146): `api.lock_reference(..., layout=...)`, `mvd reference lock --layout row|grid|columns|headless_3panel|auto` and the `layout` argument of the MCP tool `mvd_lock_reference`.
  - Candidates record their layout in an `<image>.layout.json` sidecar, which `lock_reference` and `audit_reference_sheet` now honour. A 2x2 grid candidate therefore locks cleanly on a default `reference.layout: row` project.
  - The effective layout is persisted as `ReferenceSet.layout` and forwarded to turnaround-video generation.
  - `auto` refuses ambiguous aspect ratios, and an unannotated square portrait still raises `ConfigError` unless `--single` is used.
- **Realism helpers** (#328, SF-134): `api.is_realistic_visual_style(*texts, is_realistic_style=None)` and `api.is_manifest_realistic_style(manifest)`. The typed `is_realistic_style` flag is authoritative. Without it, a compact negation-aware fallback reads the style text, so "no photoreal", for example, is not realistic.
- **Solo lip-sync listener-bleed warning** (#335, SF-145): `api.check_solo_lipsync_listener_bleed_risk(manifest, shot_ids=None)` returns `ListenerBleedWarning`s for multi-person solo-singer `lipsync` shots without safe silent-listener staging. The warnings appear in `check_assets()` pre-render warnings and in `plan_lint` telemetry (`solo_lipsync_listener_bleed`).
- **Vocal effort tiers** (#333, SF-28): `VocalDynamics.effort_tier` (`intimate` / `moderate` / `belt_peak`) and `VocalDynamics.minor_key_somber`.
  - Tiers come from stem-autopsy regimes, or else from per-shot bar intensity relative to the song's vocal p10–p90 spread.
  - Lip-sync stills get a hands-free, tier-matched physical effort clause. Somber minor-key peaks drop smiles unless `ShotSpec.smile_intended` is set.
  - Flat or frozen vocal delivery in QC retries with `RetryOverride.vocal_effort_boost`.
- **Prop condition invariants** (#333, SF-28): `PropDesign.condition_invariant` locks a recurring hero prop's physical condition across shots. B-roll stills of a prop without a locked plate fall back to an approved performance still featuring it. Still Vision QC also checks physical plausibility: malformed repeating mechanisms, impossible ignition sources and substituted materials.
- **Typed chest-up wardrobe** (#320, SF-131): `WardrobeState.upper_body` and `WardrobeState.upper_body_source_hash`. Close-up and medium-close prompts and Vision QC use the typed chest-up look, and ignore it once the description or accessories change.
- **Compaction telemetry** (#322, SF-131): `CompiledAttempt.budget_compactions` records clean semantic compaction separately from `budget_drops`. `CompiledAttempt.effective_word_budget` is checked by `check_shot_invariants`.
- **Direction-beat severity** (#334, SF-127): `DirectionBeatCheck.severity` (`hard` / `soft`) and `present_in_frame1`, with the new metrics `beats_hard_failed`, `beats_soft_missed`, `beats_soft_reversed`, `beats_soft_failed`, `beats_soft_failed_<aspect>` and `beats_waived_frame1`.

### Changed

- **Mix Mode defaults** (#338, SF-178): the default `mix.clip_seconds` is now `8.0` (was `6.0`). New projects created with `mvd init` / `api.init_project` get `mix.visual_pacing: visual_acts` from the starter template. The schema default is `per_track`, so existing `project.yaml` files without the key keep per-track assembly.
- **Default identity anchor with character references** (#321, SF-131): `resolve_shot_intent` now defaults to `IdentityAnchorMode.MINIMAL` whenever a character reference sheet is attached, regardless of `pin_character_details`, which still controls `Always:` pinning. Only character-reference roles (`reference_image*`, `reference_face*`, `reference_profile*`, `reference_three_quarter*`, `reference_video*`) count, so shots bound only to set plates or props keep `FULL`. Explicit `ShotSpec` or dialect `identity_anchor_mode` overrides still win.
- **Prompt budget packing** (#322, #323, SF-131):
  - Still prompts use a two-pass packer. Compact floors for every tier are admitted first, then full-text upgrades, so `Lighting:` / `Style:` can no longer evict the scene.
  - Adds a compact Style/Palette digest that keeps `Color tone:`, net-cost deduplication of pinned invariants against appearance, and an 18–28-word reserve for `FULL` solo shots.
  - Solo shots drop appearance clauses that `still_scene` already states word for word (multi-word, whole-phrase matches only; never on multi-cast shots).
  - Prompts whose clauses set no `compact_text` keep the previous single-pass behaviour.
- **Still prompt hygiene** (#320, SF-131): `hand_invariants` are gated on valid `MotionFacts` (omitted on face-only close-ups), `camera on center side` is no longer emitted, and accessories are scrubbed separately from base wardrobe, so no `Accessories:` label leaks. `prompt_lint` flags `camera_on_center_side`, `wearing_accessories_label` and `period_comma_join`.
- **Style-aware turnarounds** (#328, SF-134): sheet, derived, state, seed and turnaround-video prompts carry `Style:`. Stylized styles drop "Natural skin texture" and preserve structural identity rather than photographic skin. Turnaround Vision QC requires a uniform rendering medium across panels and exempts a `Look:`-requested medium translation from source photos.
- **A/B reference candidates** (#331, SF-133): candidate 2+ directives are front-loaded ahead of appearance and wardrobe, right after the layout header, instead of appended at the tail. Candidate seeds are now dispersed with `knuth_seed(base_seed, index)` instead of `base_seed + index`. Candidate 0 keeps its seed; **reruns of a multi-candidate batch will not reproduce earlier candidates 1..N**.
- **Polyphony lip-sync guard** (#332, SF-128): high lip-sync intent (`max_lipsync_share` unset or `>= 0.90`) is no longer demoted for background polyphony; genuine overlapping speaker turns still are. Stacked-vocal verses in explicitly single-speaker sections are protected before thinning. Multi-singer section headers (`[Chorus: A, B and C]`, `[Bridge: All]`) are parsed in full, and explicit ensembles are never demoted.
- **Solo lip-sync staging and OTS** (#335, SF-145): silent-listener steering now covers every solo-vocalist multi-person lip-sync section, not only verses. Over-the-shoulder framing is cleared on 3+ person shots (respecting `user_locked_type` and raw overrides). OTS stills get an affirmative anti-cloning clause (`ots_staging`), and Vision QC flags a foreground silhouette that clones a midground cast member (`subject_count`).
- **Direction-beat tiering** (#334, SF-127): only hard beats (`mouth_state`, `camera_move`, `prop_or_framing`, and `primary_action` / `gaze_or_pose` when hard or unspecified) cap `vision_spec` below its hard minimum. Soft acting beats apply a ranking penalty of 0.03 per beat, capped at 0.06, and never fail a passing take. On approved-Frame-1 video, `gaze_or_pose` and `mouth_state` beats already present in Frame 1 are waived. `beats_missed` / `beats_reversed` now count hard beats only.
- **Anthropic streaming** (#326, SF-143): the Anthropic backend uses `messages.stream()` when available, so long planning calls keep proxies alive, and falls back to `messages.create()` for clients without it. Mid-stream timeouts map to `LLMUnavailableError`; corrupt streams map to `LLMError`.
- **Planner system prompts** (#333, #334, #335): `BIBLE_SYSTEM` and `SHOTS_SYSTEM` translate negative acting bans into positive staging, restrict OTS to two-person shots, and preserve hero-prop condition. Both stay under 600 words.

### Fixed

- **Accidental grid rejection** (#327, SF-146): 1536x1536 grid candidates, including `seed_from_photos(..., lock=False)`, no longer fail to lock on default row-layout projects.
- **Negated realism cues** (#328, SF-134): phrases such as "not photoreal" no longer count as realistic in the legacy text fallback.
- **Dangling punctuation** (#320, #331): `., ` / `.; ` joins in still prompts and `..` / `.,` in sheet clause joins are normalized, preserving abbreviations.

### Compatibility

- `schemas/manifest.schema.json` is regenerated for `WardrobeState.upper_body` / `upper_body_source_hash`, `ShotSpec.framing_device`, `ReferenceSet.layout`, `PropDesign.condition_invariant`, `VocalDynamics.effort_tier` / `minor_key_somber` and `RetryOverride.vocal_effort_boost`. All are optional, and existing manifests load unchanged.
- The new `project.yaml` keys (`mix.visual_pacing`, `qc.image.edge_border_check` / `edge_border_hard`, `qc.video.dissolve_detection_enabled` / `dissolve_struct_sim_max`) are optional. `edge_border` is advisory by default. `temporal_dissolve` is hard by default; set `qc.video.dissolve_detection_enabled: false` to restore the previous video QC.
- Multi-candidate reference, plate and prop batches draw different seeds for candidates 1..N (see SF-133 above).
- Character-referenced shots render shorter `MINIMAL` identity anchors unless a profile or shot pins `identity_anchor_mode: full`.

## [2.18.0] - 2026-12-31

Minor release: multi-take coverage takes get model-aware length caps and stay on one visual setup per group, and coverage takes are always sliced to their used frames before video super-resolution (SF-110).

### Added

- **`TemporalSpec.max_coverage_take_sec`** (#318, SF-110): an optional, model-agnostic profile field. The router hydrates it with the rest of `temporal`, and the planner uses it as the coverage take cap when `video.multi_take_max_seconds` is unset.
- **`UpscaleWindow.segments` / `UpscaleSegment`** (#318): disjoint source-frame slices packed into one upscaled clip. Segments are validated as ordered, non-overlapping and packed; `schemas/manifest.schema.json` is updated.

### Changed

- **Coverage planning** (#318):
  - Handles are budgeted inside the take cap on hard-cut sides, while non-cut entry and exit transitions keep full handles. Takes never exceed the cap or overflow fixed-duration tiers.
  - Long rapid bursts are split asymmetrically, and `coverage_cut_times` stay readable (at least 0.75 s apart, at most 32).
  - Every take in a `coverage_group` shares one `visual_setup` and `setting`, in planning and in assembly intercutting.
- **Slice before VSR** (#318): coverage takes and intercut shots are always sliced to their used frame ranges before upscaling, even with `upscale.trim_handles: false`.
  - Each slice is upscaled separately, so temporal VSR never crosses a jump seam.
  - A take with zero used frames makes no VSR calls.
  - Upscaled chunks rejoin through a frame-exact FFmpeg `concat` filter (`format=yuv420p,setsar=1,setpts=N/(fps*TB)`) instead of the concat demuxer, and the frame rate is range-checked.
  - Segmented upscales drop source audio; assembly muxes the mix.

### Fixed

- **Concat seams** (#318): the concat-demuxer path could duplicate a frame at a seam when 16 fps sources were upscaled to 24 fps.
- **Synthetic companion setups** (#318): split companion shots outside any `coverage_group` (such as `s002_pc`) again get a resolved `visual_setup` instead of an empty one.

### Compatibility

- `video.multi_take_coverage` stays opt-in (default `false`), so projects that don't enable it plan and assemble as before.
- The new fields are optional: older manifests and profiles load unchanged, and an empty `segments` list means a single contiguous window.

## [2.17.0] - 2026-12-31

Minor release: vocal delivery is now measured from audio, and Vision QC reports a typed defect taxonomy instead of prose that downstream code re-parsed with regexes (SF-113, SF-114).

### Added

- **Audio-measured vocal delivery** (#310, SF-113): stem analysis now detects loud, aperiodic harsh/screamed vocals (`HARSH_DELIVERY_CUE = "harsh_vocal_energy"`) alongside the existing whisper and belt regimes, kept disjoint at -14 dBFS. Delivery is classified over 0.5 s active-frame windows, so breath pauses no longer read as whispers.
- **`TrackProfile.harsh_vocals` and `TrackProfile.whispered_vocals`** (#310): optional fields that refine `extreme_vocals`; `schemas/analysis.schema.json` is updated.
- **`DefectTag` taxonomy** (#311, SF-114): an 18-member closed enum (`camera_angle`, `framing`, `subject_count`, `background_drift`, `prop_duplication`, `plate_mismatch`, `anatomy_hand`, `pose_mismatch`, `lipsync_tracking` and others), grouped into structural, conditioning and temporal tag sets.
- **Structured `CheckResult` fields** (#311): optional `defect_tags`, `repair_scope` (`localized_inpaint` / `structural_regenerate`) and `present_in_frame1`; `schemas/manifest.schema.json` is updated. Vision QC and deterministic checks (prop drift, mirror, trademark, hand crop) fill them.

### Changed

- **Extreme-vocal detection** (#310): when the vocal stem has measured activity, audio decides and style prose cannot override it. Without a vocal stem it falls back to a clause-scoped text parse with no word dictionary, so instrument descriptions such as "growling synth bass", "screaming guitar" or "whispered hi-hats" no longer set `extreme_vocals`.
- **Per-span lip-sync gating** (#310): predominantly aperiodic (screamed or whispered) vocal spans are kept out of lip-sync shots. Gating switches off when such vocals cover more than 85% of the track, so an all-screamed song still gets lip-sync shots.
- **Genre bonus** (#310): the +1.5 `rock` bonus now applies only to `harsh_vocals`; whispered and vocoder tracks no longer get it.
- **Retry, repair and model-limit routing** (#311): `retry.py` and `generation/runner.py` route from `defect_tags`, `repair_scope` and `present_in_frame1` instead of 14+ prose-parsing regexes (`retry.py` goes from 15 regexes to 4). `detect_model_limit` aborts early only on real persistent ceilings, never on ordinary `framing`, `plate_mismatch` or `anatomy_hand` misses.
- **Vision verdict parsing** (#311): tags are normalised for case, spaces and hyphens, deduplicated and capped at 8; unknown tags are dropped.

### Fixed

- **Linear-time style clause splitting** (#310): long whitespace runs in a pasted `style.md` no longer cause quadratic regex backtracking (50k spaces took minutes before this fix).

### Compatibility

- All new fields are optional and omitted when unset, so older manifests and analyses load unchanged. Judges that return the legacy `defect_scope` / `frame1_defect` keys are bridged to the new fields.
- Checks recorded before 2.17 carry no `defect_tags` and their prose is no longer parsed. Only the `structural_defect` metric that 2.16 already wrote still triggers structural regeneration; background-drift, conditioning and model-limit routing apply once the shot is QC'd again.

## [2.16.0] - 2026-12-30

Minor release: structured shot semantics replace prose dictionaries. The planner now emits typed people, locomotion, lighting and focal-object hints; QC waivers and preflight coverage read those hints instead of regex word lists. Vocal and language detection also moves to linear-time structural parsing (SF-115–SF-119).

### Added

- **Typed shot semantics** (#312, SF-115):
  - New optional `ShotSpec` fields: `contains_people`, `subject_locomotion` (`stationary` / `in_place` / `traveling`), `is_flashback`, `lighting_change` (`none` / `darken` / `brighten` / `strobe` / `moving_source`), `expected_open_mouth`, `expected_oscillation`, `expected_extra_faces` and `ensemble_stage`.
  - New optional `Character` fields: `role_aliases` and `is_nonhuman_or_stylized`.
  - All of these are omitted when unset, so older manifests and workers are unaffected. `schemas/manifest.schema.json` is updated.
  - The shot-writer prompts ask the LLM to fill these fields.
- **`ShotSpec.focal_objects`** (#314, SF-117): the shot writer lists the distinct physical hero objects in each shot, leaving out characters, wardrobe, architecture and lighting.
- **`CompiledAttempt` QC metadata** (#313, SF-116): `still_matches_spec`, `motion_matches_spec`, `mirror_staging` and `shot_intensity` record whether the rendered prompt still matched the spec.

### Changed

- **Uninhabited B-roll** (#312): this is resolved from `contains_people`, then `is_uninhabited`, then current `motion_facts.people_visible`. A minimal prose fallback is the last resort. Typed flags apply only while the still prose matches the spec.
  - In the prose fallback, the shot's declared bible prop names are masked before scanning, so a prop like "Carved Hand Drum" never reads as a person.
  - Role aliases shared by two characters are ignored.
- **QC waivers from typed fields** (#313):
  - Video and image QC waivers (lighting change, open mouth, oscillation, extra faces, non-human faces) come from `ShotSpec` / `Character` fields. They apply only when the spec is current: no prompt override, raw bypass or user-owned attempt.
  - Legacy regex fallbacks are deliberately minimal. Projects planned before 2.16 may see more QC retries until they are re-planned.
- **Preflight reference coverage** (#314): `lint_reference_coverage` checks structured bindings (`focal_objects`, `shot.props`, `prop_focus`, settings, characters) against declared bible entities. It no longer chunks prose nouns, and the 1,158-word stopword list is removed.
- **Vocal and language detection** (#315, SF-119):
  - `profile_track` parses vocal register, gender, group and language cues structurally and in linear time, replacing the instrument lookahead regexes.
  - "Two female singers trading verses" now reads as a duet.
  - `[Interlude: Quartet]` and `[Cello Quartet]` no longer force group vocals.
- **Genre keywords** (#315): `mvdirector.audio.genre` classifies `gospel`, `choral` and `unplugged` styles as ballad.

### Removed

- Prose homonym dictionaries for B-roll people detection (#312) and the preflight noun-chunker stopword list (#314).

## [2.15.0] - 2026-12-30

Minor release: downloadable lyric captions and YouTube chapters, a model-agnostic shot delete/merge primitive, stem-aware instrument grounding in planning, planner-set composited surfaces, and smoother still-image Ken Burns pushes.

### Added

- **Lyric captions & YouTube chapters** (#299, SF-25): new `mvdirector.captions` module, `api.export_captions()` and `mvd captions` write non-burned `<output>.srt` / `<output>.vtt` from timed user lyrics and a single-song `<output>.chapters.txt` (first chapter at `00:00`, 10 s minimum spacing, rule problems returned as warnings). Supports `--intro-offset`, `--max-chars` and `--draft`. Opt-in `video.emit_captions` and `video.emit_chapters` (default `false`) write the sidecars during `mvd assemble`; failures only log a warning.
- **Shot delete/merge primitive** (#305, SF-88): new `mvdirector.shot_edit` with `merge_or_delete_shot_in_manifest()` / `merge_or_delete_shot_in_manifest_dict()`, `ShotMergeError`, `ShotMergeResult` and `resolve_max_merged_shot_seconds()`, plus `api.merge_or_delete_shot()` (run lock + atomic save). The surviving neighbor absorbs the span with zero gaps or overlaps, keeps its still, and only its video is invalidated; dangling chapter, draft-grid and cutaway references are cleaned.
- **Stem presence in planning** (#308, SF-97): `StemAutopsyReport.stem_active_spans` (bleed-suppressed, default `{}`), `CANONICAL_STEMS`, `StemPresence`, `stem_role_to_canonical()` and `resolve_stem_presence()`. The Visual Bible request gets track-wide instrument constraints and each shot batch gets `present_stems` / `absent_stems` plus instrument-grounding rules; unmeasured stems stay unknown. `check_stem_instrument_staging()` adds a report-only `absent_stem_instrument_staging` plan-lint warning. `schemas/analysis.schema.json` updated.

### Changed

- **Planner sets `Shot.composited_surface`** (#300, SF-68): the shot writer may reserve a blank `screen`, `mirror` or `sign` for planar replacement. Such shots skip coverage groups, multicut, burst and static-insert consolidation, null `diegetic_text` (screen/sign) or `mirror_staging` (mirror), and lose the surface on any rule-based, cutaway, promotion or pacing rewrite. Cutaway rescue snapshots round-trip it.
- **Drum cues gated by stems** (#308): `drum_fill_transition` / `percussive_swell` motion cues are skipped on shots where drums are measured absent.

### Fixed

- **Still-image Ken Burns jitter** (#298, SF-69): still-image fallback and draft hold-still pushes now share the static micro-push's bounded supersampling (4x up to 2048 px, 2x up to 8192 px, 1x above), convert to `yuv444p` ahead of `zoompan` to avoid even-pixel 4:2:0 crop snapping, and round the crop center. Filter parameters are allowlisted. Expect about 2 s extra encode per 5 s 1080p still clip.

### Tests

- **FFmpeg 9.x mux deadlock** (#303): the synthetic mux helper no longer passes output `-t` with `-itsoffset` + rawvideo and caps FFmpeg threads, and the test session bounds unbounded `media.run()` calls at 60 s so a wedged tool fails fast.

## [2.14.0] - 2026-12-30

Minor release: multi-angle set photo uploads with per-angle provenance, verbatim preservation of uploaded angles during turnaround synthesis, and angle-aware Vision QC user-photo precedence (SF-83).

### Added

- **Per-angle set plate provenance** (#304, SF-83): optional `SetDesign.panel_sources` (`wide`/`reverse`/`side`/`detail` → `original` | `ai_generated`), omitted when empty so older manifests and workers are unaffected; `schemas/manifest.schema.json` updated. `SetDesign.has_user_photo_plate(angle=None)` resolves creator-photo precedence per angle.
- **Angle photo locking** (#304): `generation.plates.lock_plate_panel`, `normalize_plate_angle`, `compose_plate_turnaround_sheet` (quadrant order matches `split_sheet(..., "grid", panel_names=PLATE_ANGLE_NAMES)`) and `compose_direct_turnaround_if_complete`.
- **`preserve_uploaded_angles`** (#304), default `True`, on `generate_turnaround` / `lock_turnaround` and `api.generate_plate_turnaround` / `api.lock_plate_turnaround`: uploaded originals are kept verbatim, only missing angles are synthesized, and no GPU lease is taken when all four angles are uploaded.

### Changed

- **Angle-aware Vision QC** (#304): set-plate ground-truth and user-photo exemptions follow the angle panel actually attached to the shot (single-pass and blind-observer).
- **Turnaround seeding** (#304): turnaround generation falls back to an uploaded angle panel when `SetDesign.plate` is unset. `lock_plate` and `edit_plate` keep `plate_is_user_photo` and `panel_sources` accurate (an AI edit marks that angle `ai_generated`).

### Security

- Panel paths are rejected when absolute, containing `..`, or passing through a symlink anywhere under the project root.

## [2.13.0] - 2026-12-29

Minor release: video Vision QC inherits an approved Frame 1's mouth posture on non-singing clips, a pre-flight open-mouth check for starting stills, and target-face attribution plus a closed-mouth guard for lip-sync scores (SF-82).

### Added

- **`mvdirector.qc.check_still_open_mouth()`** and `StillOpenMouthReport` / `DEFAULT_STILL_OPEN_MOUTH_THRESHOLD`: model-agnostic pre-flight check of whether a starting still's foreground faces have an open mouth, so hosts can warn before rendering a `performance` / `lock_mouth` clip from it. Takes a path or array; rejects symlinked, non-regular, empty, oversized and decompression-bomb files (#302).
- **Lip-sync target-face attribution:** `SyncMeasurement` gains optional `face_box`, `face_center_x` and `face_height_fraction`, and the `lipsync` check records `scored_face_index`, `detected_face_count`, `target_face_matched`, scored face position/height and mouth-openness stats (`mouth_open_std`, `mouth_open_delta`, `mouth_open_p95`). Multi-face solo shots with face embeddings score the matched target vocalist (#302).
- **`lipsync.measure_vocal_mouth_activity()`**: mouth-openness dispersion over the contiguous active vocal span (#302).

### Changed

- **Approved Frame 1 mouth posture is inherited** in video Vision QC (`_VIDEO_SCOPE_NOTE`, direction-beats rubric, Blind Observer note and shot spec) for `performance` and `lock_mouth` clips: only new articulation across frames 2 -> N is penalized, so a still that already shows an open mouth no longer burns retries against an impossible "mouths closed" rule. Stills, unapproved starts and `continue` handoffs are unchanged (#302).
- **Closed-mouth lip-sync guard:** a high lip-sync score is capped below `lipsync_min` (`closed_mouth_anomaly`, `raw_correlation` kept) when landmarks show the scored mouth stayed closed through the vocals; whisper/soft delivery, held vowels, stylized characters and missing landmarks are exempt (#302).
- `VideoQC.close()` releases a lazily created mouth landmarker, and `QualityGates.close()` now closes `VideoQC` (#302).

## [2.12.0] - 2026-12-29

Minor release: lip-sync, facial vitality and artifacts now outrank minor spec nitpicks when picking an exhausted shot's best take, a config toggle for polyphonic lip-sync demotion, hero-prop placement continuity, climactic chorus pacing, and four new typed motion/continuity hazards.

### Added

- **Polyphonic lip-sync toggle** (`planning.suppress_polyphonic_lipsync`, strict bool, default `true`): gates the pre-thinning polyphonic solo `LIPSYNC` → `PERFORMANCE` demotion and the post-direction polyphonic backstop. Set `false` to keep solo lip-sync across harmony or stacked-vocal passages (#297).
- **Hero-prop placement continuity** (`PropPlacement`: `carried` / `mounted` / `resting`; `Shot.prop_placements`): the shot writer reports each visible hero prop's placement; within a run of consecutive same-set performer shots a shot without a placement inherits the last one, a single-shot `A → B → A` blip is stabilized, and b-roll props are always `resting`. Remaining jumps surface in prompt lint as `prop_placement_jump`, and the active placements are fed to the next shot batch (#297).
- **Typed motion and continuity hazards** (`MotionFacts.liquid_or_multi_stage`, `static_prop_moves`, `doorway_parallax`, `mood_mismatch`): reported by the shot writer and retry rewrites, linted as `liquid_or_multi_stage_motion`, `broll_static_prop_drift`, `doorway_parallax_hazard` and `mood_tone_mismatch`, and extracted by the composed-prompt audit with verbatim-quote verification (no new prompt regexes). Locked-off b-roll with props also gets a "keep props stationary" motion clause (#297).
- **Climactic chorus tightening:** with `video.cut_mode: scored`, a high-energy section whose planned average shot length lags its Visual Bible `section_beats[].target_asl_sec` by more than 15% is re-solved with a tighter window (respecting the floor and editorial locks). The final high section uses its window maximum as the target when no `target_asl_sec` is given (#297).

### Changed

- **Exhausted best-take ranking:** `AssetState.best_attempt()` still ranks clean passing takes first. When no take passed, it now prefers takes without fatal hard failures, then lip-sync, artifact cleanliness and facial vitality, ahead of a minor verified `vision_spec` miss (score ≥ 0.35) (#297).
- **Wide performance blocking:** single-performer wide `PERFORMANCE` stills get an off-center rule-of-thirds blocking cue, unless `camera_side` is `center` or the scene already stages symmetry (#297).
- **Rule-based b-roll fallbacks** rotate set dressing, motifs, vantages, framing, camera move and motion phrasing across consecutive fallback cutaways instead of repeating one template (#297).
- **Audio-jargon lint** no longer flags a term that names a declared `visual_bible.props` entry (whole-phrase match) (#297).

### Fixed

- **Polyphonic turn sweep is linear again:** `_polyphonic_spans_from_turns` copied the remaining turn list on every iteration (O(N²)), so 5,000 alternating turns took ~20 ms locally and over 0.5 s on loaded CI runners. It now scans by index with the same early exit.

## [2.11.0] - 2026-12-28

Minor release: opt-in FLF2V static camera pinning for drifting locked-off shots, start/end framing parity for auto end frames, a structured redesign escalation for complex timing and prop shots, cross-prompt audit findings persisted on shots, and new forensic QC rubric items.

### Added

- **FLF2V static camera pinning** (`video.flf2v_static_pin_on_drift`, default `false`; `video.flf2v_static_pin_max_share`, default `0.20`): when a locked-off, non-locomotion, non-lip-sync shot fails QC for camera or framing drift, the retry may pin the FLF2V end image to the start still (`Shot.flf2v_static_pin`, `RetryOverride.flf2v_static_pin`). Guardrails: never on lip-sync or audio-driven shots, dance or travel, shots with an end frame, driving video or zoom guide, or non-static `camera_move`; at most the configured share of shots per song. `ProfileRouter.resolve(..., static_pin_active=)` routes pinned shots to FLF2V and drops the pin on explicit or escalation overrides to a non-FLF2V profile (#291).
- **Start/end framing parity for auto end frames** (`video.end_frame_framing_parity_guard`, default `true`; `qc.image.check_end_frame_framing_parity`): an auto-generated FLF2V end frame whose aspect ratio, layout, palette or subject scale (face or foreground box) departs from Frame 1 is rejected, with a looser scale tolerance for locomotion shots (#291).
- **Redesign escalation for complex motion** (`retry.complex_motion_redesign`, default `true`; `MotionFacts.complex_prop_or_timing`): after two trailing visual or motion failures on the same profile with no rewrite in between, a shot the planner tagged as multi-actor timing or fine-motor prop manipulation gets a `rewrite_prompt` with a structural simplification that also proposes a before/after cut redesign (`AttemptPlan.propose_cut_redesign`). Untagged shots fall back to structure only (two or more characters with a prop, or two or more props with hands in frame); B-roll and lip-sync-only failures are excluded. The same rule appears as the `complex_timing_or_prop_manipulation` model-limit category (#291).
- **Cross-prompt audit findings** (`Shot.prompt_audit_findings`, `PromptAuditFinding`): the composed-prompt audit now also extracts `direction`, `prop_pluralization` and `multi_spinner` claims, keeps only those whose verbatim quote appears in the prompt, and flags Frame-1 facing that conflicts with motion travel (`facing_motion_direction_conflict`) and singular hero props pluralized in motion (`singular_prop_pluralized_in_motion`), plus a `multi_spinner_scene` advisory. Findings carry the `prose_hash` of the audited prose, so consumers ignore them once the prose changes (#291).
- **Forensic QC rubric:** Vision QC now checks cyclic and rotational physics (spinners, wheels and fans turning inconsistently) and hand anatomy: palm-side nails, wrong-side thumbs (palm/back chirality), and fused or featureless fingers (#291).

### Changed

- **Assembly always strips clip audio:** `clip_command` passes `-an` and maps only the video stream, so audio embedded by a generation profile never reaches the master mix (#291).

## [2.10.0] - 2026-12-28

Minor release: audio-to-audio sync alignment, a Frame-1 lip-sync readiness check, background-cutout conditioning, viewer-retention pacing, lip-sync tail cutaways with an opt-in mouth-rescue composite, framing-device post hooks, a section lighting anchor, and expressive singing stills with a `video_params_hook`.

### Added

- **Audio-to-audio sync alignment** (`qc.lipsync.measure_audio_xcorr`, `media.extract_audio_mono`): for profiles that output their own audio, lip-sync QC cross-correlates the clip's embedded audio with the shot's audio slice (vocal-band GCC-PHAT with decoy checks, plus an envelope fallback for vocoder output). `sync_delay_seconds` now comes only from a trusted source: audio xcorr, then the neural sync scorer, else `0.0`. A raw mouth-vs-loudness lag never drives `sync_delay_compensation`, older manifests included (`is_trusted_sync_delay_metrics`). New metrics: `sync_delay_source`, `audio_xcorr_lag_seconds`, `audio_xcorr_confidence` (#285).
- **Frame-1 lip-sync readiness check** (`lipsync_still_readiness`, `qc.image.lipsync_still_readiness_hard`, default `false`): flags `lipsync` stills whose singer's mouth is open before a vocal onset of at least `lipsync_still_pre_onset_silence_min_seconds` (`0.15`), above `lipsync_still_pre_onset_max_mouth_open` (`0.05`), or whose head yaw exceeds `lipsync_still_max_yaw_deg` (`28`). It's advisory until made hard. `VocalDynamics.pre_onset_silence_seconds` and `sustained_vowel` drive a closed-mouth Frame-1 cue and an open-vowel motion cue (#286).
- **Background-cutout conditioning** (`generation.cutout`): a model-agnostic `BackgroundRemovalHook` protocol, neutral-grey compositing, a perimeter clutter detector, and contained derived cutouts at `<asset>/cutouts/<stem>_cutout.png`. Generation conditioning prefers the cutout, while display, provenance and QC keep the original. Each cutout records the SHA-256 of its source in the PNG, and the resolver uses it only while it matches the current source bytes, so a replaced reference never conditions through a stale cutout. `ComfyClient.node_supports_input` and friends feature-detect optional node inputs (#287).
- **Lip-sync tail cutaway** (`Shot.tail_cutaway_at_seconds`, `Shot.tail_cutaway_source_shot_id`): when a caller sets them, assembly cuts to a B-roll cover at that shot-relative time. QC records `tail_cutaway_recommended_at_seconds` from the post-vocal tail score but never sets the fields itself. Also added: outer-lip mouth boxes (`mouth_box_*` metrics) and `extract_bilabial_phoneme_anchors()` for M/B/P closure and W lip-rounding reviewer anchors (English spelling rules) (#289).
- **Opt-in feathered mouth-rescue composite** (`video.lipsync_rescue_feathered_mouth_composite`, default `false`): blends the lower face of a lip-sync rescue take onto the best prior take, with colour matching and an eye-line ceiling (#289).
- **Framing-device post hooks** (`framing_overlays`, `device_transitions` on `mvdirector.post_assemble`): `clock`, `countdown` and `counter` timeline overlays rendered as alpha badges over the master, plus `grid_tile_flip`, `phone_swipe_up`, `crt_channel_snap` and `strip_scan_reveal` device transitions (`TimelineTransition.params`). Text is sanitized and rendered by Pillow, audio is stream-copied, and transitions split at the real cut even in clamped windows (#292).
- **Section lighting anchor** (`lighting_anchor_image`): under `planning.section_continuity_lock`, a still receives the nearest earlier passed or approved still from the same contiguous section and setting as an environment and lighting reference. Flashbacks, `CONTINUE` handoffs, explicit anchors and `REPAIR_STILL` are skipped (#293).
- **Expressive singing stills and `video_params_hook`**: `lipsync` stills get an upper-face expression clause matched to the delivery regime (belt, whisper, normal), keeping the mouth relaxed and excluding hidden or obscured faces, locked mouths, inserts, distant subjects and repairs. `api.generate(..., video_params_hook=...)` lets a caller add sampler inputs per shot. Existing and retry params always win, reserved structural and media keys are blocked, bad values are rejected, and a failing hook is logged and ignored (#294).

### Changed

- **Viewer-retention pacing** for lip-sync and narrative videos (visual videos exempt): planning puts a visible face on screen by 0:05 and on-camera singing by 0:10 when vocals start before then. It caps pre-chorus B-roll cutaways at 2.5 s and replaces the lingering outro hold with a cut on the final beat. A faceless opening shot may be promoted to a character shot unless `user_locked_type` is set (#288).
- **`video.hit_aligned_ending`** (opt-in, default `false`): trims a decaying non-vocal outro to the song's final strong beat with a short fade. This shortens the song's own audio, so the master no longer matches the uploaded track's length (#288).
- Static-check waivers for passing lip-sync now require that upper-face vitality checks didn't fail or alert (#286).

### Fixed

- **Fresh installs broke `import librosa`:** numpy 2.6.0 (released 2026-12-28) is newer than every stable numba, so resolvers paired it with a numba pre-release that calls the removed `np.row_stack`. `numpy` is now capped at `<2.6` until a stable numba supports it.

## [2.9.0] - 2026-12-28

Minor release: section-vocalist resolution with a post-plan vocalist validator, safer exhausted lip-sync fallback, budget-aware lip-sync run-breaking, affirmative hand-posture prompts, and an advisory default for the hand-crop gate.

### Added

- **`planning.planner.resolve_section_vocalists()`, `resolve_shot_singers()` and `validate_manifest_vocalists()`**: deterministic section-header vocalist resolution and an idempotent post-plan validator. It syncs `Shot.singers`, guards solo-verse spillover and expands unison/full-cast sections and finales to the active cast. Ensemble header cues are composed from words, not an enumerated phrase list (#284).

### Changed

- **`qc.image.hand_crop_hard` now defaults to `false`**: enabling `qc.image.hand_crop_check` runs `hand_anatomy_crop` as an advisory check until it is calibrated. Set `hand_crop_hard: true` to keep it a hard, repairable gate (#280).
- Exhausted `lipsync` shots convert per `retry.lipsync_fallback_mode` only after a QC-evaluated failed clip in the current reset cycle. Lead-vocal shots no longer force `broll`, and advisory checks no longer feed retry prompt rewrites (#282).
- `_thin_lipsync` run-breaking only runs while over budget and below `max_lipsync_share` 0.90. It stops once back within budget, never mouth-locks chorus/hook/drop landings or frontal close-ups, and keeps automatic mouth-locked inserts wide or three-quarter (#283).
- Vocal close-up, turnaround-sheet, genre-directing, glitch-guard and rapid-vocal prompts replace chin/collar/face-hand prohibitions with affirmative lower-frame posture cues. The mouth-obstruction rewrite keeps a microphone low at chest height (#281).

## [2.8.0] - 2026-12-28

Minor release: source-photo ground-truth identity audit for reference sheets and an FFmpeg thread cap for assembly.

### Added

- **Source-photo identity audit** (`api.audit_reference_sheet(..., source_photos=...)`, `generation.reference.audit_reference_sheet`, `VisionJudge.judge_reference_sheet`): up to `MAX_AUDIT_SOURCE_PHOTOS` (4) uploaded photos are sent ahead of the candidate sheet as labelled ground truth, and `character_match` is scored on every angle against them, so a consistent lookalike sheet fails. Photos are validated before any LLM call (symlinks on the file or a parent directory, non-regular files, empty or >50 MiB files, decompression bombs and corrupt images raise `ConfigError`); with photos supplied, an omitted `character_match` fails. `None`/`[]` keeps the previous behaviour (#277).
- **`video.ffmpeg_threads`** (1–64, default `null`) and `MVD_FFMPEG_THREADS`: caps `-threads`, `-filter_threads` and `-filter_complex_threads` on every assembly FFmpeg call (clip conforms, transitions, concat, true-peak measurement, AAC encode, mux). Unset leaves FFmpeg argv unchanged (#278).

### Changed

- `audit_reference_sheet` now also refuses a candidate sheet inside a symlinked directory (top-level macOS `/tmp` and `/var` aliases excepted) (#277).

## [2.7.0] - 2026-12-27

Minor release: sustained-note lip-sync cutaways with a 35% hybrid default, an opt-in assembly glue pass, a hand-crop anatomy gate, comparative scale anchors, cross-shot contact-sheet QC, blank composited surfaces with starting QC profiles, and a declarative `timeline.json` with post-assembly hooks.

### Changed

- **Default lip-sync share is now `0.35`** (`planning.max_lipsync_share`, hybrid/narrative mix). Projects that still carry the previous stock `0.45` keep genre auto-tuning (rap/hip-hop lifts to `0.60`, instrumentals drop to `0.0`) as before (#268).
- **Sustained-note cap on by default** (`planning.cap_sustained_lipsync: true`, `planning.sustained_lipsync_max_seconds: 2.5`). Existing projects whose `project.yaml` has no such key pick it up on their next re-plan; set it to `false` to keep the old behaviour (#268).

### Added

- **Vocal sustain detection and sustained-note cutaways** (`Analysis.vocal_sustains`, `audio/analysis.py`, `planning/planner.py`): held vowels (>= 2 s of continuous vocal energy, low articulation) are found on the vocal stem. A lip-sync hold over the cap keeps its articulated head on camera and cuts the held tail away on a beat; mostly-held shots become mouth-locked `performance`. The final sung shot is never touched, hook/chorus shots are never fully demoted, and mouth-locked tails are staged wide (#268).
- **Assembly glue pass** (`video.same_set_color_match`, `video.halation_strength`, `video.static_micro_push`, `video.section_transition`; all opt-in): same-set colour matching, post-concat halation and grain, a supersampled sub-pixel micro push on static clips, and transitions only on song-section boundaries. With grade, halation or grain on, the timeline is re-encoded once after concat (#267).
- **Hand-crop anatomy gate** (`qc.image.hand_crop_check`, opt-in): hands are found with MediaPipe (full frame plus overlapping 2x2 tiles for small hands), cropped at native resolution, enlarged to >= 448 px, and traced by the vision judge in one batched call (`hand_anatomy_crop`) before video spend (#269).
- **Comparative scale anchors** (`PropDesign.scale_anchor`, `Character.scale_anchor`, `SetDesign.scale_bounds`, `VisualBible.scale_intimate_to_massive`): rendered once per prompt where they apply, with monumental depth cues only on exterior wides; the hero-prop rubric checks scale against hands and body and exempts deliberately stylized scale (#271).
- **Cross-shot contact-sheet scale QC** (`qc.cross_shot_continuity`, `api.audit_cross_shot_stills()`): approved stills are grouped by setting and recurring prop into labelled contact sheets and audited in one batched call per cohort for scale outliers; advisory only (#274).
- **Blank composited surfaces** (`Shot.composited_surface`: `screen`, `mirror`, `sign`) reserve a surface as clean blank glass or signage for later compositing; nothing in the planner sets it yet (#273).
- **Starting QC profiles** (`mvd init --qc-profile balanced|strict|lenient|stylized`): `balanced` equals the defaults; the others are hand-set starting points to tune per project (#273).
- **Declarative `timeline.json` and post-assembly hooks** (`mvd timeline`, `video.emit_timeline`, `mvd post`, `mvdirector.post_assemble` entry points, `schemas/timeline.schema.json`): the timeline is built from the same resolved edit plan as `mvd assemble`. Sidecars record a `source_video` fingerprint, and `mvd post` rebuilds a sidecar that no longer matches the input video (#272).

### Fixed

- **Final mux could run past the last video frame:** the stream-copy muxes in `assemble` and mix mode relied on `-shortest`, which FFmpeg 7/8 does not honour reliably for copied video (outputs several seconds too long under load). Both now also cap at the exact video length with `-t` (#268).

## [2.6.0] - 2026-12-27

Minor release: typed shot facts and section/prop/mirror continuity in planning, state-bound wardrobe accessories, new advisory Vision QC checks (trademark, mirror physics, hero-prop drift), salvage-by-grade, a duplicate-clip guard, palate-cleanser cutaways, polyphony-aware lip-sync routing and the "two rerolls, then redesign" retry rule (#246-#266). New manifest/analysis fields all have defaults, so older files still load. Every new QC check is advisory (weight 0) unless its `qc.*_hard` flag is set, and the new planning passes that change default behaviour (`planning.palate_cleanser`, `planning.section_continuity_lock`) are off by default.

### Fixed

- **Grid turnaround panels bound by content** (`generation/reference.py`): `assign_grid_panels_by_content()` runs the face analyzer on each 2x2 crop and rebinds slots by what they show, instead of trusting quadrant position. `face` takes the single-figure crop with the largest face (re-cropped head-and-shoulders from the front figure when there is no close-up, dropped when no face is found), `back` takes a faceless crop, multi-figure crops never bind to an identity slot, and a multi-figure `front` rejects the sheet. Image models often put the back or a profile+back figure in the face quadrant, which fed back-of-head crops into face identity slots. `seed_from_photos` applies it to grid sheets; if no analyzer is available or no face is detected in any crop, panels are unchanged.
- **Assembly intercut no longer scrambles intro/outro sequences:** with `video.assembly_intercut` on, a run of high-intensity non-lip-sync shots in an Outro (e.g. final strike → lay the sticks down → stand beside the drum) was beat-sliced and re-ordered A/B/C, so the resolution played out of order. Shots in intro/outro/coda/ending/prologue/epilogue sections now keep their planned order unless they are explicit multi-take coverage of one moment (`coverage_group`).
### Added

- **Hero-prop state progression** (`PropDesign.states`, `Shot.prop_states`, `planning/prop_continuity.py`): transforming props move forward through typed states only (flashbacks exempt); unstated shots inherit the latest state; intermediate-state b-roll cutaways after the prop is established become close-up detail inserts. Prompts name the state; both unheld and held regressions surface in `prop_state_regression` lint output and route through the targeted `glitch_guard` rewrite pass so prose aligns with the held state.
- **Hero-prop drift QC** (`VisionVerdict.prop_drift`, `qc.prop_drift_hard`): the judge checks hero props against their attached reference for silhouette, scale and supporting surface and reports results in a separate `vision_prop_drift` check that is advisory (weight 0, not hard) by default; setting `qc.prop_drift_hard: true` promotes listed hero-prop drift to a blocking failure. Unplated props fall back to the first reviewer-approved establishing still as a QC-only reference.
- **Mirror staging** (`ShotSpec.mirror_staging`, `MirrorDefect`, `qc.mirror_qc_hard`): shots where a performer faces a mirror get paired optical staging in still and motion prompts (foreground pose, mirror boundary and the reflected pose derived from typed `face_visibility`), and a reflection-physics Vision QC audit reported as a separate `vision_mirror` check (`missing_reflection`, `subject_inside_mirror`, `reflection_pose_mismatch` or, for video, `reflection_motion_decoupled`). The check is advisory (weight 0, not hard) by default; setting `qc.mirror_qc_hard: true` promotes it to a hard structural failure with a re-stage hint. Typed fields only, no new prompt regexes.
- **Section continuity lock** (`planning/section_lock.py`, `planning.section_continuity_lock`, default `false` in OSS): per-batch shot direction now constrains each shot prompt to the section's declared sets (`allowed_sets=[...]`). When `planning.section_continuity_lock` is enabled, consecutive shots of one section hold one bible-declared set (emitting `section_set_relocked` lint/telemetry and routing relocked shots through `glitch_guard` targeted rewrite so prose moves onto the anchor set), one key-light color temperature (dropping only planner-generated warm/cool clashes while preserving user-owned `lighting_override` edits via `raw_override` or `ShotSpec.lighting_override_user_owned`), and one camera side on exterior sets. Typed fields only (`SetDesign.sections`, `LightingPolarity` → `ColorTemperature`, `Shot.camera_side`); flashbacks and sets declared for any section are untouched. New prompt-lint warnings `section_set_relocked`, `section_set_teleport`, `section_lighting_whiplash` and `section_weather_mismatch` report relocks and what the lock cannot decide.
- **`SetDesign.weather`** (`dry`, `post_rain_wet`, `raining`, `snowing`, `foggy`): rendered identically on every shot of an exterior set, with its effect on the performer on close-ups. The bible reply now also carries each set's typed `lighting_polarity` (loose values such as "Golden Hour" are coerced; unknown values become `null`).
- **State-bound wardrobe accessories, compiler transition negatives, and accessory-bleed QC** (`models.py`, `planning/wardrobe.py`, `planning/resolver.py`, `planning/planner.py`, `planning/prompts.py`, `generation/reference.py`, `generation/runner.py`, `qc/vision.py`, `planning/prompt_lint.py`, `schemas/manifest.schema.json`, `scripts/count_prompt_regexes.py`):
  - `WardrobeState.accessories` separates removable state-specific items from permanent `Character.invariants`; validated via `sanitize_rule_list`, merged positively into character/sheet prompts when omitted from `description`, and backward-compatible with existing manifests.
  - Pure, regex-free `planning/wardrobe.py` (monitored by `scripts/count_prompt_regexes.py`) computes previous-state-first, capped (`MAX_TRANSITION_NEGATIVE_TERMS = 6`) transition negatives via pure set difference over typed wardrobe states with default-state resolution (`wardrobe=None` -> `wardrobe[0]`), co-star protection, and plain case-insensitive whole-phrase prose/prop suppression, wired into `resolve_shot_intent` (before Tier 0 `content_safety_checker`), reference-sheet generation (`reference.py`), and `ShotRunner` fallbacks.
  - Vision QC (`qc/vision.py`) audits absent accessories per character (with `approved_frame1_video` temporal-delta compliance) and on turnaround sheets/videos (`judge_reference_sheet`, `judge_turnaround_video`).
  - Static bible linter (`prompt_lint.py`) adds `bible_invariant_wardrobe_accessory_conflict`.
- **Typed motion facts** (`ShotSpec.motion_facts`, `Character.hand_invariants`): the shot-writing LLM now reports, next to its prose, what that prose stages: whether anyone is in frame, the body region the action needs (`face` / `upper_body` / `hands` / `waist` / `full_body`), whether the hands show, whether the head moves, whether a gesture repeats on the beat, whether the subject travels (`none` / `in_place` / `travels`), and whether they speak. The facts carry a fingerprint of the prose they describe and stop applying as soon as that prose is edited (unless re-stamped on LLM rewrite/repair/retry). Guards read them instead of growing word lists. A faceless `performance` shot that reports nobody in frame becomes uninhabited `broll`. A close-up whose action needs the waist or full body widens to `medium` (lip-sync stays within `lipsync_widest`). Stationary lip-sync skips word-list travel rewriting when the facts say the subject stays put (logging any legacy-detector disagreement in log-only calibration mode). Closed-mouth shots whose action speaks, and tight vocal shots with a repeated on-beat gesture, go to the glitch guard's targeted LLM rewrite. Tight vocal shots with no hands in frame add "Hands relaxed, out of frame." and leave `hand_invariants` (rings, hand tattoos) out of the prompt. Belt cues skip "head drive" when the action already moves the head. Without facts (older manifests, rule-based shots, edited prose) behaviour is unchanged, and the prompt-regex count stays at 327.
- **Trademark / watermark gate** (`qc/vision.py`, `qc/common.py`, `config.py`): the vision judge now lists unrequested brand logos, broadcaster/network marks and AI-generator corner watermarks in a new `VisionVerdict.trademark_bleed` field (at most 5 sanitized entries of up to 60 characters), and `vision_checks` reports them as a new `vision_trademark` check. Requested brand/mark names come from typed fields only (the shot's `diegetic_text` and the names of `PropDesign` entries bound to `shot.props`). They are passed to the judge as `Requested brands/marks`, and the deterministic backstop allows a listed mark only when one of those names appears in it as a whole token run. Free prose (bible style/concept, prompts, overrides) is never parsed for names; the judge sees it in the specification and decides in context. The check is advisory (weight 0, not hard) unless the new `qc.trademark_bleed_hard` (default `false`) is set, and a failed still is eligible for in-place still repair. No manifest schema change; old verdicts default to an empty list.
- **Palate-cleanser cutaways and hero vocal anchoring** (`planning/planner.py`, `config.py`), behind a new `planning.palate_cleanser` flag (default `false`).
  - **Cutaways:** inside shot direction (after the doc-2 guards, before role inference and prompt repair/lint), a contiguous hard cut that follows a wardrobe change (an unset state reads as the character's first declared state) or a sharp close-up angle switch on the same character (90+ degrees of face yaw, a face out of silhouette/obscured, or a low angle against a high one; a 45-degree frontal-to-three-quarter cut does not count) gets an uninhabited `broll` cutaway `<id>_pc` of `palate_cleanser_seconds` (default `2.0`, beat-snapped). It is carved from the previous non-lip-sync performance shot's tail, else from the next shot's head (a lip-sync shot keeps at least 2s and re-reads its timed lyrics). Prompts come from the shared rule-based cutaway builder; framing is medium (medium close-up under 1.5s); the Step-6 `visual_setup` tier is inherited. Total duration and the other cuts are unchanged; ids are de-duplicated.
  - **Never touched:** hooks, locked types, coverage groups, short shots, chained (`continue`) or blend/flash boundaries, non-contiguous pairs, and shots pinned to driving/previz video or first-last frames. Cutaways are capped at `palate_cleanser_max_share` (default `0.12`) and never push b-roll past `max_broll_share`.
  - **Hero anchoring:** long close lip-sync takes (> `hero_vocal_max_extreme_angle_seconds`, default `2.5`) are re-anchored before the non-facial lip-sync demotion: a profile/rear/obscured face becomes three-quarter (frontal for a duet) and an overhead/worm's-eye/dutch/over-the-shoulder angle becomes eye-level, each only when it was the extreme part. User-owned raw prompts are skipped. Numeric fields reject booleans and the flag is strictly boolean.
- **"Two rerolls, then redesign" video retry rule** (`retry.py`, `config.py`): new `retry.max_identical_prompt_attempts` (default `2`; `null` turns it off).
  - After that many failed video attempts in a row with the same motion prompt (blank prompts, errored and vision-unverified attempts skipped; a profile escalation or a rewrite starts a new run), a `new_seed`, `rewrite_prompt` or `adjust_params` pick becomes a `rewrite_prompt` with `AttemptPlan.structural_simplify=True`. It works on the default `[new_seed, rewrite_prompt, adjust_params]` ladder, at most twice per cycle, within `max_qc_retries_per_shot`.
  - The rewrite model gets a `STRUCTURAL SIMPLIFICATION (required)` section: one continuous action consistent with the opening frame, cause-and-effect collapsed into one movement, and camera calming through the `camera_move` lever (not motion prose). The subject line follows the shot: the one subject for solo shots, every staged performer kept for duets and groups (cast read from singers, characters and wardrobes), and no added people for an uninhabited B-roll.
  - With no rewrite model, or when the model's rewrite is rejected, a deterministic structural rewrite (static camera, one plain continuous movement) is used instead of a third reroll.
  - Skipped for ladders without `rewrite_prompt`, driving-video shots, pending user strategies, user-owned raw prompts and director notes.
- **Salvage-by-grade before a video reroll** (`qc/vision.py`, `qc/common.py`, `qc/video.py`, `assemble.py`, `config.py`, `calibrate.py`): a video take that fails only on a global exposure or white-balance mismatch is now accepted and fixed at assembly instead of being rerolled.
  - The vision judge sets a new `VisionVerdict.grade_only_mismatch` (default `false`) when every issue is a global exposure, brightness, contrast or white-balance mismatch.
  - In `VideoQC.evaluate` (with every other hard or weighted check passing, no missed/reversed direction beats, no frame-1 or structural defect, and the score within `qc.grade_salvage_max_margin` and >= 60% of the `vision_spec` bar), `vision_spec` keeps its raw score and is marked passed with `metrics.salvage_by_grade` if the take clears `pass_score`, recording a zero-weight `salvage_by_grade` check.
  - `plan_clips` sets `ClipPlan.grade_match` (preserved across `intercut_plans`), and assembly color-matches the take (Gaussian optimal transport, bounded `max_matrix_deviation=0.25`, `max_bias=0.15`) to the nearest clean clip of the same `setting` (ties going earlier); salvaged `CONTINUE` joins use the boundary-affine match with the same wider bounds.
  - Gated by `qc.salvage_by_grade` (default `true`) and `qc.grade_salvage_max_margin` (default `0.20`, max `0.30`). Stills are never salvaged.
  - New helpers: `qc.common.report_salvaged_by_grade(report)` and `assemble.grade_match_references(plans, manifest)`.
  - No manifest schema change.
- **Duplicate-clip guard at assembly** (`qc/dedup.py`, `assemble.py`, `config.py`): `assemble()` takes a 128-bit difference hash (horizontal + vertical gradients, on a box-downsampled frame) of three played interior frames (25/50/75%) of every generated video clip and reports pairs from different shots that match within `video.duplicate_clip_max_hamming` bits (default `12`) at every sample where both frames carry detail (at least two). Flat frames (fades, black or grainy cards) are never compared. It skips live-action clips, stills, intercut sub-clips of one shot and shared `coverage_group`s.
  - Findings are logged as warnings and written to `<output>.duplicates.json`; the file is removed when there are none.
  - Advisory only: assembly never fails on it. `video.duplicate_clip_guard` (default `true`) turns it off.
  - New public helpers: `find_duplicate_clip_plans(...)`, `duplicate_clips_sidecar(output)`, `qc.dedup.dhash` and `qc.dedup.find_duplicate_clips`.
  - No new dependency (Pillow + numpy).
- **Vocal polyphony detection and pre-thinning solo lip-sync routing** (`models.py`, `schemas/analysis.schema.json`, `audio/analysis.py`, `planning/planner.py`): `Analysis.polyphonic_windows` persists sustained overlapping-voice windows computed in the same STFT/harmonic-comb pass as `vocal_turns` (`detect_polyphonic_vocal_windows`), rejecting unison/chorus detuning (`< 2.0 st`), octave doubles (`12/24 +/- 1.2 st`), brief reverb tails, quiet backing pads (`r2 < 0.35`), and uniformly stacked single-singer mixes via track-baseline (`p25`/`median`) contrast tightening. In `direct_manifest_shots`, `_demote_polyphonic_solo_lipsync` runs ahead of `_thin_lipsync` so `max_lipsync_share` stays allocated to clean monophonic vocal shots, demotes solo `LIPSYNC` shots to mouth-locked `PERFORMANCE` without polluting `fallback_from`, preserves duet two-shots and `user_locked_type` shots, enforces a single-singer `> 50%` stacked-vocal cap and a non-zero lip-sync floor, adds a `_direct_shots` backstop (`reconcile_polyphonic_solo_lipsync_shot`) and `vocal_polyphony` cue, and reports `polyphonic_demoted` in the `shot_planning` milestone.


- **Somber vocal-mood smile gate & typed `smile_intended` planner flow** (`planning/prompts.py`, `planning/resolver.py`, `planning/compiled.py`, `planning/planner.py`, `qc/vision.py`, `models.py`): unified somber-mood resolution behind `prompts.resolve_somber_vocal_mood` with strict precedence (`ShotSpec.smile_intended` -> minimal per-field legacy smile-cue fallback -> exact `find_section_beat` emotion -> song interpretation tone), wired optional `smile_intended` onto planner `ShotCreative` (ignored on B-roll), stopped `migrate_legacy_shot` from freezing regex-inferred `smile_intended=True`, recorded a `somber_vocal_mood` resolver `TraceEntry` over effective overrides/overlays, and aligned Vision QC's `_VIDEO_SCOPE_NOTE` and `_SYSTEM` rubrics so smile penalties apply only when a somber `'Expression register'` gate is active.

### Changed

- **Glitch guard:** `mirror_reflection_drift` skips shots with `mirror_staging=true`.
- **Unplated face-led close-ups** render `Setting: <set name>, background softly out of focus` instead of the set's full wide description. Medium close-ups and wider are unchanged.
- **Bible prompt** asks for per-set `lighting_polarity` and exterior `weather`, one set per section unless intercut, and real-world shootable scale with fixed landmarks on one screen side for realistic styles.
- **Vision QC forensic rubric** (`qc/vision.py`): four new tells feed `artifact_free` / `character_match` (no new score field). They cover:
  - prominent or foreground unprompted animals or extra people, and cloned crowd poses (incidental background extras consistent with populated settings and deliberate synchronized choreography stay exempt);
  - a plain human body part rendered in place of a described non-human one (e.g. bare human feet on metal legs);
  - micro-accent drift on close-ups (freckle clusters, gold-leaf flecks, piercings, small scars);
  - close-up face seams (center seams or symmetry splits, smudges under the nose or along the lip line, eye-color or iris drift).

  `DETAIL_BY_FRAMING` asks for the face-seam check on close-up and medium close-up framings only.

- **System prompt budgets:** the Visual Bible and shot-writer system prompts were reworded to stay under their 600-word budgets with the new continuity, mirror and hero-prop rules (same rules, fewer words).
- **CI test sharding** (`tests/conftest.py`, `.github/workflows/ci.yml`): `MVD_TEST_SHARD=i/n` now balances shards by the per-test timings in `tests/.test_durations.json` (longest-first greedy packing, deterministic across xdist workers) instead of round-robin, and CI runs four shards per Python version instead of three. `MVD_STORE_DURATIONS=1` records fresh timings on a full run. The virtualenv and Numba JIT caches no longer key on the `pyproject.toml` version line, so release bumps keep warm caches.
- **Faster test suite** (`tests/`): the serial upscale resume/guard tests no longer sleep 0.15s per fake ComfyUI call (the concurrency tests keep the delay they need to observe overlap), and a new opt-in `skip_stem_and_gut_passes` fixture sends `analyze_project` down its logged "skipped" path for the blind-gut and stem-autopsy DSP passes in five tests that assert nothing about them. About 36 fewer CPU-seconds per full run; no assertions changed.

## [2.5.6] - 2026-12-24

Patch release: Draft/Final `libx264` encoding presets and public single-chapter Mix Mode helpers (#242). No manifest or config schema changes; `v2.5.5` projects load unchanged. **Behaviour changes:** encodes are faster and Draft exports are smaller and lower quality. `libx264` Draft exports now use `-preset veryfast` and Final exports `-preset fast` (normal songs) or `-preset faster` (Mix Mode chapters), down from `-preset medium`; Mix Mode chapters no longer read the mix audio file unless the HUD spectrum is enabled. Previously cached Final chapter segments stay valid and are reused.

### Added

- **Single-chapter Mix Mode helpers** (`mix_assemble.py`, #242): `MixChapterPlan`, `plan_mix_chapters(...)` (per-chapter inputs, output paths and segment-cache status) and `render_mix_chapter_segment(...)` (renders and atomically stamps one chapter, returning `(seg_path, stamp_path, rendered)`), so an orchestrator can render dirty chapters in parallel on separate workers and finish with `assemble_mix`'s stream-copy concat. `assemble_mix` is now built on the same helpers.

### Changed

- **`libx264` presets** (`media.py`, `assemble.py`, `mix_assemble.py`, #242): `media.encode_args_for(encoder, draft=...)` selects `-preset veryfast -crf 21` for Draft and `-preset fast -crf 16` for Final 1080p (including the silent-audio re-encode fallback), previously `-preset medium -crf 16` for both; Draft exports with `h264_nvenc` use `-cq 21` (was `16`) and with `h264_videotoolbox` `-q:v 65` (was `75`), and Final keeps the previous values. Mix Mode chapter segments use `-preset veryfast -crf 22` for Draft and `-preset faster -crf 18` for Final (previously `-preset medium -crf 18` for both). The chapter cache stamp already keys on `draft`, so Draft and Final segments never reuse each other.
- **Mix audio is optional for chapter rendering** (`mix_assemble.py`, #242): chapter planning and rendering only require the mix audio input when `mix.hud.enabled` and `mix.hud.show_spectrum` are both on.

## [2.5.5] - 2026-12-23

Minor feature release: creator approval and shot-type locks (#233), metadata-only manifest saves (#234), 4-tier reference slot order and Edit Frame reference preservation (#235), multi-character face QC (#236), set-plate QC visibility and a ghosting gate (#237), native-resolution output and an AAC true-peak guard (#238), and vocal acting cues with an upper-face vitality gate (#239). New manifest fields are optional and sparsely serialized; `v2.5.4` manifests and configs load unchanged (legacy manifests report `approval_schema_version: 0`). **Behaviour changes:** reviewer-approved stills and user-locked shot types are never auto-converted to cutaway or performance shots; assembled audio is trimmed to stay at or below -1.0 dBTP after AAC encoding (`video.audio_true_peak_guard`, default `true`).

### Added

- **Creator approval and shot-type locks** (`models.py`, `review/policy.py`, `generation/runner.py`, #233): `Manifest.approval_schema_version` (`APPROVAL_SCHEMA_VERSION = 1` on new plans), `AssetState.reviewer_approved_attempt`, `reviewer_approved_shot_type`, `suggested_rescue` (`RescueSuggestion`) and `clear_approval()`, `Shot.user_locked_type` and `Attempt.rendered_shot_type`. Automatic cutaway rescue and lip-sync-to-performance fallback skip approved or locked shots; exhausted shots blocked by a lock get `exhausted_reason: creator_locked_conversion` and a structured rescue suggestion instead.
- **`Project.edit_manifest_metadata()`** (`project.py`, #234): locked, metadata-only manifest edit that skips the asset-storage push; `api.approve` / `api.reject` use it.
- **Multi-character face QC** (`qc/faces.py`, `qc/vision.py`, `qc/video.py`, #236): per-character identity references, one batched crop x character `VisionJudge.judge_face_identity_matrix` call per still or clip with per-frame bipartite matching, a non-biometric head-count upper bound on `face_present` for multi-character shots, a character -> wardrobe binding matrix in `vision_character`, and interior backup frames for video identity sampling.
- **`SetDesign.plate_is_user_photo`** (`models.py`, `qc/vision.py`, #237): an attached set plate (especially a creator-uploaded photo) is ground truth for Vision QC over conflicting pre-plan text and generic room exclusions; the set plate is always sent to Vision QC at high detail, even when the image prompt drops it.
- **Ghosting rubric** (`qc/vision.py`, #237): translucent ghost silhouettes and double-exposure echoes across frames 2 -> N fail `artifact_free`.
- **Native-resolution provenance** (`models.py`, `upscale.py`, #238): `Attempt.native_width/height`, `output_width/height` and `is_upscaled`; the `emit_native_latent` workflow profile extension emits clips at native latent size; `scale_multiplier` upscalers upscale higher-resolution sources directly, and upscaling is skipped when the source already meets the target.
- **AAC true-peak guard** (`assemble.py`, `video.audio_true_peak_guard`, default `true`, #238): measures true peak after AAC encoding and re-encodes from PCM with a linear gain trim (at most two passes, never AAC-to-AAC) when it exceeds -1.0 dBTP.
- **`Shot.vocal_dynamics`** (`VocalDynamics`: `delivery_regime`, `intensity`, `breath_intake`, `vulnerability_peak`; `planning/`, `renderer.py`, #239): set at planning time and compiled into energy-matched singing acting cues, including after a later switch to lip-sync, without re-analysing audio.
- **Upper-face vitality gate** (`qc/video.py`, `qc/vision.py`, #239): plugin checks now run before the static-clip waiver, and the waiver is refused when an `upper_face_vitality` plugin fails or the generic upper-face motion score is too low; Vision QC gains a vocal-vitality rubric line for visible singing close-ups and mediums.

### Changed

- **Reference slot order** (`generation/runner.py`, `renderer.py`, #235): character bodies, then set plate, then reserved prop slots, then face panels, so 5-7 person shots keep every body reference. Edit Frame (`repair_still`) keeps the source in slot 1 alongside the same references, and the repair prompt gets a reference legend (`render_reference_legend`).
- **Vision identity limits** (`qc/vision.py`, #236): up to three references per character and `max(4, characters + 1)` face crops per call, so single-character shots also send more crops.

## [2.5.4] - 2026-12-22

Patch release: delta-only video QC on reviewer-approved stills (#225) and a smart video retry budget with hero-only escalations, vocal gating and a dedicated retry LLM (#226). Adds one optional, sparsely serialized manifest field (`AssetState.reviewer_approved`) and new optional config keys; `v2.5.3` manifests and configs load unchanged. **Behaviour change:** new shots get `retry.max_video_attempts` (default `2`) video attempts instead of `retry.max_attempts`; existing shots keep their stored budget until reset.

### Added

- **`AssetState.reviewer_approved`** (`models.py`, `review/policy.py`, `schemas/manifest.schema.json`): set when a person approves an attempt, passed or exhausted, and cleared by `reset()` and draft-grid re-picks. `AssetState.is_reviewer_approved` (approved or accepted) now guards every automatic still restart.
- **Delta-only video QC on an approved Frame 1** (`qc/vision.py`): when the still is reviewer-approved (and the shot is not a `continue` hand-off), the video spec tells Vision QC to judge frames 2 -> N only: exclusions, overlay text and cast parity fail only when newly introduced after Frame 1.
- **Approved Frame-1 short-circuit** (`generation/runner.py`): a video attempt that fails solely on a static defect inherited from an approved still is kept for review (`exhausted_reason: approved_frame1_defect`) instead of burning more video retries. Mixed temporal, beat, mechanical or unverified failures still retry.
- **Marginal `vision_spec` soft pass** (`qc/video.py`, `qc.video.vision_spec_soft_pass_min`, default `0.60`): a video spec score between this floor and the hard minimum passes as advisory when every other check passes and the weighted score clears `pass_score`.
- **Video retry budget** (`config.py`): `retry.max_video_attempts` (default `2`, `null` falls back to `retry.max_attempts`, capped by `max_attempts` unless set explicitly) with at most one opening-window bonus attempt. `ProjectConfig.attempt_budget(start, kind=...)` returns the still or video budget.
- **Hero-only escalations** (`retry.py`, `ProfileEscalationRule.hero_only`): rules that only hero shots (explicit `workflow_class: hero`, opening window, intensity >= 0.85, or chorus/hook/drop/climax close-ups) escalate through, with up to two extra video attempts while a hero tier remains. `is_hero_shot()` is public.
- **Diminishing-return bailout** (`retry.diminishing_return_min_delta`, default `0.05`): stops video retries early when two consecutive failed attempts on the same profile gain less than the delta (including the failed hard checks' own scores).
- **Vocal gating** (`qc/lipsync.py`, `qc.video.lipsync_min_active_vocal_ratio`, default `0.25`): lip-sync is skipped (face presence still measured, without neural inference) when too few frames carry vocal energy; non-finite envelope frames count as inactive.
- **Dedicated retry LLM** (`retry.llm`, `api.py`): optional lighter model for retry prompt rewrites, checked by `mvd check-llm` and run preflight; defaults to the main `llm`.
- **Deterministic lip-sync retry** (`retry.py`): the first lip-sync/face-presence-only video failure on a lip-sync shot calms the camera and head motion without calling the retry LLM, also alongside a profile escalation.
- **Lip-sync preflight warnings** (`generation/preflight.py`): unbound multi-cast lip-sync shots, framings outside `qc.video.lipsync_framings` and non-frontal `face_visibility`.

### Changed

- **Escalation chain exhaustion** (`retry.py`): never declared while an eligible rule still offers a next tier; refusal-only rules constrain later QC escalations so a refused vendor is not re-entered.
- **Per-shot QC cost cap first** (`generation/runner.py`): the plateau/diminishing bailout yields to `retry.max_qc_cost_per_shot_usd` so `qc_cost_limit` is recorded.

## [2.5.3] - 2026-12-22

Patch release: still-prompt budget, silhouette crowd and uninhabited B-roll fixes (#228), companion props, location-bound wardrobe and closed-mouth vocal scrubbing (#229), and single-cast performance face QC (#230). Adds one optional, sparsely serialized manifest field (`ShotSpec.is_uninhabited`); fully backward-compatible with `v2.5.2` manifests.

### Added

- **`ShotSpec.is_uninhabited`** (`models.py`, `schemas/manifest.schema.json`): optional typed flag for B-roll shots (`true` empty scene, `false` anonymous people/hands/footwear, `null` inferred from scene text). One resolved `is_uninhabited_broll` decision now drives the still prompt, negative prompt and `ShotRunner` negatives.
- **Location-bound wardrobe** (`planning/planner.py`): Visual Bible rules that bind wardrobe states to distinct sets or indoor/outdoor polarity let a character return to that location's costume under `wardrobe_monotonic`. Irreversible ("never returns") rules and chronological/section-ordered progressions keep strict monotonicity; flashbacks don't change present-day location state.

### Fixed

- **Unplated still prompt starvation** (`planning/renderer.py`): new `environment` budget tier keeps setting/lighting ahead of flavor text when no location plate is attached, with clause-boundary trimming (no mid-phrase endings), compacted descriptions for props already bound or named in the scene, and a backdrop-grounding cue when a character reference is attached without an environment reference.
- **Silhouetted background crowds** (`planning/resolver.py`, `planning/renderer.py`): `background_crowd_silhouetted` (from silhouette visibility, scene text or bible rules, ignoring architectural silhouettes and negations) switches the anti-clone note to anonymous backlit silhouettes instead of "varied everyday attire".
- **Uninhabited B-roll leakage** (`planning/renderer.py`, `planning/prompts.py`): performer/vocal wording is stripped from style and garment/unbound-instrument wording from palette on empty B-roll; the Visual Bible prompt keeps `style` to medium/texture and `palette` to color.
- **Static-insert companions** (`planning/planner.py`): synthesized `PERFORMANCE` companions no longer inherit unmentioned detail-insert props (`BROLL` companions keep them).
- **Wardrobe mismatch lint/repair** (`planning/prompt_lint.py`, `planning/prompt_repair.py`): garment-lift transition suppression is limited to garment objects, with a single-cast `primary_character_id()` fallback when `shot.character` is unset.
- **Closed-mouth vocal leaks** (`planning/prompt_lint.py`, `planning/prompt_repair.py`): rapping/singing/chanting/"spitting bars" delivery on mouth-locked shots is detected and scrubbed across genres, without touching knocking actions or ambient "singing" subjects (wind, kettles, birds).
- **Single-cast performance face QC** (`qc/image.py`): the "explicitly empty cast" exemption now applies only to multi-character manifests, so single-cast performance shots always run face checks.

## [2.5.2] - 2026-12-22

Patch release: Round 15 planning and prompt fixes (#223). No manifest schema changes; fully backward-compatible with `v2.5.1` manifests.

### Changed

- **Unified camera-phrase detection** (`planning/resolver.py`, `planning/renderer.py`, `planning/planner.py`): the three separate camera-phrase parsers now share one `find_camera_move_matches()` helper with negation propagation, anatomy-tilt guards (e.g. "tilts her head" is not a camera tilt), and bounded, ReDoS-safe quantifiers.
- **Auto-tuned `planning.max_lipsync_share` is persisted** (`api.py`): after `manifest.json` is saved by a full `mvd plan`, the tuned share is written back to `project.yaml`. Skipped during `phase="treatment"`, for transient `video_style` overrides, for symlinked configs, and when the on-disk config differs from the one used to plan.

### Fixed

- **Static-detail-insert splitter** (`planning/planner.py`): companion takes are now built fresh, as contrasting non-singing shots with exterior/interior grammar parity and angle/framing contrast against parent and neighbor shots, instead of cloning adjacent lip-sync prompts or leaking internal boilerplate.
- **LLM prose sanitizer and Doc 2 guards** (`planning/planner.py`, `planning/prompts.py`): quoted lyric cues, framing labels, mouth-state prose, and camera clauses are scrubbed in linear time; `hands_detail` is clamped to `STATIC`; Doc 2 fallback guards no longer stack contradictory camera cues onto short or static shots. Quadratic backtracking in `_SPEC_MOUTH_CLAUSE_RE` / `_CAM_PREFIX_RE` on 20 KB adversarial input is fixed (3.9 s → ~10 ms).

## [2.5.1] - 2026-12-21

Patch release: reviewer-initiated retry accounting, profile-aware render sizing, typed receding rear-crowd alignment (#209), and a temporary CI audit ignore for an unfixed upstream Pillow advisory (#221). All new manifest fields serialize sparsely and remain backward-compatible with `v2.5.0` manifests.

### Added

- **`AssetState.reviewer_reset`** (`schemas/manifest.schema.json`, `models.py`, `api.py`, `review/policy.py`, `generation/runner.py`): sparsely serialized opt-in flag set by human rejections, repairs, recreations, and take swaps (and self-healed on `approve` / `accept_still` for pending superseded videos), ensuring the first subsequent render is never blocked as an autonomous QC retry under `retry.max_qc_cost_per_shot_usd` (`qc_cost_limit`) while keeping automatic retries governed.
- **`ShotSpec.background_crowd_receding`** (`models.py`, `planning/planner.py`, `planning/prompts.py`, `planning/resolver.py`, `planning/renderer.py`): sparsely serialized opt-in flag gated via `allows_receding_rear_crowd()` to non-OTS rear-view non-lipsync singer shots (with `ClampRecord` enforcement and governed renderer clauses).
- **`ResolvedProfile.resolve_render_size()`** (`comfy/profiles.py`, `generation/runner.py`, `generation/draft_grid.py`): enforces profile `max_long_edge` / `max_short_edge` bounds and `size_multiple` grid alignment across stills, videos, and draft contact-sheet QC (including when explicit `draft_width` / `draft_height` are configured).

### Fixed

- Lock-free `api.regenerate_still(hold_project_lock=False)` rollback (`_restore_shot_after_failed_run`) now requires explicit `rollback_baselines` so failed runs cleanly delete sparsely omitted fields (`reviewer_reset`, `retry_override`, etc.) without clobbering concurrent sibling shot edits.
- CI (`pip-audit`) temporarily ignores `CVE-2026-137940` in `pillow==13.0.0` (fixed in unreleased Pillow `13.1.0`; `mvdirector` does not use `PIL.ImageMath`) (#221).

## [2.5.0] - 2026-12-21

Minor release: latency redesign hooks (#213, Milestones 1–4) plus workflow/UX (#217) and prompt, reference and QC (#218) batches. All new options are optional and default to the previous behaviour; existing projects, manifests and `analysis.json` files load unchanged.

### Added

- **Latency hooks:** `planning.shots_llm` (separate LLM slot for shot direction), `planning.stable_batch_cache_prefix` (default `false`; byte-stable planner batch prefix for prompt caching), `llm.max_retries` and `qc.vision_transient_retries` (cap nested transient retries when a fallback VLM is active).
- **Shot-scoped persistence and sync:** `Project.merge_shot_updates()` uses an optional `StateStore.patch_shots(...)` (handles fields the serializer omits, such as a cleared `retry_override`) and then `AssetStorage.push_paths(...)`, so shot edits persist and upload only what changed. `LocalStateStore` keeps the full-save fallback.
- **Per-shot provider routing:** the `ShotAwareComfyProvider` protocol (`lease_for_shot`, `shot_pool_limit`) and validated `shot_workflow_overrides` in `api.generate()` / `ShotRunner` run multi-pool generation in one DAG pass with per-pool concurrency caps; pool slots are always released on abort.
- **`planning.max_broll_share`** (`0.0`–`1.0` or `null`): caps character-free cutaways by screen time in `lipsync` and `narrative` styles. `0.0` keeps performers on screen in every shot (plan-time conversion, shot-LLM instruction, and runner fallbacks to performance instead of b-roll).
- **`closeup_face_panel` routing** for tight close-ups, and `WorkflowTemplate.autogrow_image_slot_index()` / `order_reference_triples()` so `Picture 1..N` prompt tags match the autogrow image order after optional loaders are pruned.

### Changed

- Compiled still prompts carry Visual Bible appearance and wardrobe anchors for every on-screen character plus an exact performer count, with tighter background-crowd guards and word budgets, and rear/silhouette cast kept without wardrobe.
- Vision QC receives the shot's set plate (validated path, sanitized label) so signage, posters and windows really present in the uploaded set are not flagged.
- Image QC requires every singing performer's face in 3+-singer shots and checks the smallest singing face, not just the second.
- `mouth_leak` QC measures mouth movement over a ~1 s sliding window and needs sustained opening, so brief breaths pass while silent-shot talking still fails.
- Lock-free `repair_still` writes a shot-scoped diff (including staged repair masks/markup) instead of saving the whole manifest under the run lock.

### Fixed

- Dropping an optional image loader also removes resize/scale nodes that only fed autogrow slots, so ComfyUI no longer rejects the pruned graph.
- Sequential lip-sync fallback to performance sets `lock_mouth`, and empty-scene lip-sync prompts are replaced with rule-based direction when cutaways are disallowed.

## [2.4.1] - 2026-12-21

Patch release: lyric timing fixes (#216). No config or schema changes.

### Fixed

- **Section markers before estimation:** `analyze_project` now applies `music.section_markers` *before* spreading untimed lyric lines, so estimated lines fill the gaps around the manual sections instead of being computed first and then overwritten.
- **Untimed-line estimation (`estimate_missing_timings`):** vocal windows are normalized (non-finite/empty spans dropped, overlaps merged) and untimed runs are spread only across genuine vocal activity inside their gap. Short (≤1 s) padding or reverb tails that merely cross a gap boundary are ignored. Out-of-order or straddling anchors no longer collapse unrelated gaps or leapfrog past their neighbours.
- **Silent intros/outros:** a trailing untimed run after the last word-aligned line stays inside the detected vocal windows instead of being smeared across an instrumental outro. The song `duration` (new keyword argument) bounds the run only when the controlling anchor is a manual section marker or no vocal windows exist.
- Line ends are cumulative and clamped, so floating-point drift can't push the last line past its gap or produce `end < start`.

## [2.4.0] - 2026-12-21

Minor release: fixes from the non-QC beta QA report (#212) — user section boundaries, more accurate tempo, multi-singer tuning, cleaner exclusions, and fewer false preflight prop warnings. Adds an optional `music.section_markers` config field and a `manual` lyric `timing_source`; existing projects and `analysis.json` files load unchanged.

### Added

- **Section markers (`music.section_markers`):** up to 64 `{label, start, end}` time ranges that re-time the lyric lines under a matching `[Section]` header during `mvd analyze`. Lines with monotonic timings are shifted and stretched into the span, otherwise spread by syllable weight, and marked `timing_source: manual`. Downstream lip-sync, vocal-coverage, segmentation, and pacing logic treats `manual` like `aligned`. `apply_section_marker_overrides_with_report` returns the labels that matched nothing.
- **`TrackProfile.explicit_section_singers`:** set when explicit (non-inferred) section headers name two or more singers, so `mvd tune` no longer recommends acoustic diarization for group vocals the lyrics already assign.

### Changed

- **Tempo:** `detect_beats` refines `beat_track`'s hop-quantized tempo from the beat grid (trimmed mean of inlier inter-beat intervals, used only within ±15% of the raw tempo). On synthetic click tracks the error drops from up to ~1.8% to ≤0.12%.
- **Render order:** stills are grouped by model profile with groups ordered by their earliest shot, so Shot 1's profile renders first while checkpoint swaps stay at zero.
- **Exclusions:** `normalize_exclusions` and negative prompts drop compound entries (`"cash and jewelry"`) whose parts are already listed.
- **Preflight:** the reference-coverage prop lint ignores numbers, gestures, body parts, irregular verbs, predicative adjectives, and abstract music/time nouns.

### Fixed

- Section markers that contradict lyric order (a later section placed before or inside an earlier marked span) are skipped and reported as unmatched instead of scrambling line order.
- Estimated lines that overlap or contradict a marked section are re-spread into the gap between their anchors, so two lyric lines no longer claim the same moment; aligned lines never move.

## [2.3.0] - 2026-12-21

Minor release: the Prompt Compiler overhaul (Cuts 1–3). One compiled object per attempt now drives generation, QC, and retries; `ShotSpec` is the single source of truth for shot prose and framing; and QC retries apply typed conditioning levers instead of rewriting prose. Backwards compatible with `2.2.x` manifests: legacy shots (`spec` absent) are migrated on load, and every new manifest field is optional. Manifests written by `2.3.0` that carry the new fields are not readable by older `2.2.x` builds (`StrictModel` forbids unknown fields).

### Added

- **`CompiledAttempt` single-truth seam (`planning/compiled.py`):** each attempt runs `resolve_shot_staging → resolve_shot_intent(..., kind, capabilities) → render_compiled_attempt` once; generation, local QC, `VisionJudge`, and the remote QC executor read that object (published in flight through `use_active_compiled_attempt()` / `get_active_compiled_attempt()`). `Attempt.resolved_intent_digest` records which compile rendered an attempt.
- **Prompt outcome log:** `(ShotSpec, prose, CompiledAttempt, first-pass QC, human approval)` tuples are appended to `assets/prompt_outcomes.jsonl` (symlink-safe, advisory-locked, capped at 64 MiB) and read back with `load_prompt_outcome_tuples()`.
- **One-way `ShotSpec` writes:** `update_shot_spec(shot, **fields)` validates through `ShotSpec` and mirrors `still_scene` / `motion_action` / `framing` / `camera_angle` into the legacy export fields, never the reverse. `scripts/check_prompt_writers.py` enforces it in CI.
- **Typed `RetryOverride` on `AssetState.retry_override`:** `unbind_props`, `drop_plate`, `plate_angle`, `framing`, `face_visibility` (stills) and `unbind_props`, `camera_move` (videos), merged additively, validated at write time and warn-and-stripped on load. `AssetState.reset(..., keep_override=False)` clears it.
- **Structured retries:** `RetryPolicy` proposes a `RetryAction` (typed levers plus bounded prose) re-compiled through the resolver/renderer, with a deterministic fallback, conditioning-failure pre-emption of `repair_still` / `new_seed`, per-field edit fingerprints, and a `restart_still` director-note handoff gated by the runner's still-restart budget.
- **`Shot.driving_video_prompt`:** relight prompts for driving-video shots, separate from retry overrides (legacy relit shots are backfilled on load).
- Priority-aware prompt budgeting (`fit_prompt_budget_with_report`) that keeps identity, wardrobe, and invariant clauses whole; plan-time duration splits for overlong hands-detail shots; `check_shot_invariants`; typed `ShotCreative` enums; Mix Mode `ShotSpec` generation.
- Shallow-DOF focal-sharpness QC (4×4 tile top-quartile floor) for hands-detail, tight-insert, and close-up stills, with shot-aware blurry-still fix hints.

### Changed

- Legacy shots migrated on load sync `shot.framing` to the migrated framing (matching the runtime `effective_shot_framing` already used by generation and QC); lip-sync framing is clamped at the configured `planning.lipsync_widest_framing`.
- Hands-only detail inserts are clamped to a static camera, no face identity anchors, and no mouth cues.
- Genre audio jargon (for example "on the snare") is replaced with visual cues in motion prompts.
- Passing still checks score with `floor_passing_score`, matching vision identity, lip-sync, and tie-breaker scoring.
- `scripts/count_prompt_regexes.py` ratchet lowered to 327.

### Fixed

- Black lip-sync carrier videos are bounded by the audio duration (`-shortest` alone let libx264 overrun the audio).
- Concurrent manifest merges no longer resurrect fields that an edit explicitly removed (for example a cleared `retry_override`).
- Auto-unbound props are passed to Vision QC; `HANDS_DETAIL` portrait leaks and redundant Mix Mode camera phrasing are removed.

## [2.2.2] - 2026-12-20

Patch release: a 1.5 s standalone clip floor for scored cuts, short-clip motion guidance and glitch-guard checks, and no automatic FLF2V on clips under 1.5 s. It is backwards compatible with `2.2.1`: no new parameters, and the manifest schema is unchanged.

### Fixed

- **Short-clip motion floor (`planning/scored_cutter.py`, `planning/planner.py`, `#207`):** with `video.multi_take_coverage` off, scored cuts and section retiming never produce a standalone clip shorter than 1.5 s (capped by `video.max_clip_seconds`), so fast genres no longer render sub-second clips with too few frames to show motion. `minimum_floor()` reports the same floor for plugin cuts. With multi-take coverage on, sub-second flash cuts are unchanged.
- **Short-clip glitch guard and planning (`planning/glitch_guard.py`, `planning/prompts.py`, `planning/planner.py`, `#207`):** clips of 1.5 s or less are marked `short_clip=true` with single-beat guidance for the LLM. The glitch guard flags a single sequential or mid-clip phase, a single timestamp split, more than 30 words or 2 sentences, and slow dolly/crane travel on clips of 1.2 s or less. It ignores spatial and adjectival uses ("next to", "the next wave", "back then") and negated phrases.
- **No automatic FLF2V on very short clips (`planning/prompts.py`, `generation/runner.py`, `#207`):** `is_high_drift_flf2v_candidate()` and automatic end-frame generation skip clips under 1.5 s (`MIN_AUTO_FLF2V_SECONDS`), unless the call forces it or the shot sets `requires_first_last_frame`.

## [2.2.1] - 2026-12-19

Patch release: hands-detail framing locks, lip-sync closed-mouth rewrite guards, section-wide cutaway prop variety, and Frame-1 camera-angle exemptions in video QC. It is backwards compatible with `2.2.0`: no new parameters, and the manifest schema is unchanged.

### Fixed

- **Hands-detail inserts (`planning/resolver.py`, `planning/renderer.py`, `retry.py`, `#205`):** hands-only `PERFORMANCE` shots (also detected from `still.prompt_override`) lock the camera (pull-back, tilt-up, crane-rise, orbit, and lateral track become `static`), drop the "mouth remains closed" clause and frontal facial invariants, skip the face identity anchor, and keep framing on the hands and focal object. Rear-view performance shots drop the closed-mouth clause too. A video retry that reports a face or torso leak on a hands insert adds a locked-framing invariant.
- **Lip-sync closed-mouth rewrites (`planning/prompts.py`, `planning/resolver.py`, `retry.py`, `#205`):** new `strip_closed_mouth_directives_for_lipsync()` removes "lips closed", "mouth shut", "no wide-open mouth", and similar clauses from active (not mouth-locked) `LIPSYNC` motion prompts, LLM video rewrites, and the deterministic retry fallback, while keeping unsmiling cues such as "no smile" and "jaw set". Removing a whole-sentence directive leaves no stray punctuation or dangling "with"/"and". Smile failures on lip-sync video retries ask for a serious vocal expression instead of closed lips.
- **Somber vocal mood (`planning/prompts.py`, `#205`):** resolute, urgent, defiant, angry, fierce, grim, bleak, brooding, stoic, tense, weighted, gravity, and gravitas now count as somber for smile suppression. Physical uses ("gravity-defying", "zero gravity", "weighted vest") do not.
- **B-roll cutaways (`generation/runner.py`, `planning/renderer.py`, `#205`):** rule-based cutaways avoid props already used by any b-roll shot in the same section, not only the previous shot, and b-roll motion prompts keep up to two focal props inside the frame.
- **Video QC scope (`qc/vision.py`, `#205`):** static framing scale and camera angle, elevation, or horizon tilt inherited from frame 1 are never hard-failed on video. Normal open-mouth articulation on active lip-sync shots is never penalized, and only a broad cheerful grin counts as a tone mismatch on solemn or defiant vocals, on stills and video. Retry issue matching also treats "leaves the frame", "vanishes", and "absent from frames" as framing failures.

## [2.2.0] - 2026-12-19

Minor release: optional QC LLM spend accounting under the per-shot QC cost cap, a vendor-neutral pre-escalation QC tie-breaker hook, sampled lip-sync benchmarking, faster CPU SyncNet scoring, and prompt, planning, and QC fixes from draft-cut review. It is backwards compatible with `2.1.0`. Every new parameter is optional and defaults to the old behavior, and the manifest schema is unchanged.

### Added

- **QC LLM spend under the QC cost cap (`llm/base.py`, `generation/runner.py`, `api.py`, `#202`):** optional `qc_llm_cost_estimator` on `generate`, `regenerate_still`, and `repair_still`. Vision QC and prompt-rewrite LLM calls are reported through thread-isolated call telemetry (`collect_call_telemetry()`), added to `Shot.qc_retry_cost_usd`, and counted in the `retry.max_qc_cost_per_shot_usd` check before each autonomous retry. Retry telemetry `cost_delta_usd` includes this spend without counting it twice. With no estimator nothing changes.
- **Pre-escalation QC tie-breaker hook (`qc/tiebreaker.py`, `plugins.py`, `generation/runner.py`, `api.py`, `#202`):** optional `pre_escalation_tie_breaker` (`PreEscalationTieBreaker` protocol, validated `PreEscalationTieBreakerRequest` / `PreEscalationTieBreakerResult`). It is asked only about lip-sync-only failures, before a GPU retry or `lipsync_fallback`, stays inside the QC cost cap, and treats any error as `abstain`. When a tie-breaker is configured, lip-sync clips keep their vision and identity QC even after a lip-sync hard fail, so a tie-breaker `pass` can never promote a take vision QC did not grade (`keep_vision_after_lipsync_failure()`); this adds vision QC calls on those clips. Rescued takes are judged against the same effective bar as the gate, including `opening_threshold_margin`. A `mvdirector.qc_tiebreakers` entry-point group is declared for plugins, but nothing loads it yet.
- **Sampled lip-sync benchmark (`bench/lipsync.py`, `cli.py`, `#202`):** `mvd bench lipsync --sample-takes N --sample-others M --seed S` scores a deterministic, shot-stratified sample to bound the cost of slow or external scorers. The summary and markdown report record the sampling.

### Changed

- **Faster CPU SyncNet scoring (`qc/syncnet.py`, `qc/video.py`, `#203`):** unshifted audio embeddings are cached and rolled for decoy shifts instead of being re-encoded four more times per clip. The cache is keyed to the audio it came from, so reusing prepared visual features with a different track re-encodes. On CPU, clips with more than 125 sliding windows (about 5.6 s) are scored at `window_stride=2`, with `lag_frames` rescaled to 25 fps units. Lag on those clips moves in 80 ms steps, so CPU and GPU scores for the same long clip can differ slightly near `lipsync_min`.

### Fixed

- **Stationary lip-sync sanitizer (`planning/prompts.py`, `#203`):** noun uses such as "with the march", "a long walk", or "quiet retreat" are kept, while real subject travel ("breaks into a run down the hallway", "leads the march down the boulevard") is still removed.
- **Background lock and vehicles (`planning/prompts.py`, `retry.py`, `#203`):** the plural `buses` is now matched as a vehicle, and the Frame-1 background lock uses positive phrasing ("no newly entering moving figures or passing traffic") instead of a bare "vehicles" token that could add phantom vehicles.
- **Hands inserts (`#203`):** possessive leads ("The Narrator's hands grip...", "Her calloused fingers...") are treated as hands-detail shots when no face cue is present, without matching compounds such as "drum head".
- **Wordless vocal sections (`planning/planner.py`, `#203`):** `LIPSYNC` shots with no lyrics, no aligned-lyric overlap, and a non-singing pose become mouth-locked `PERFORMANCE` shots, so background vocals no longer drive mouth motion.
- **Cutaways (`#203`):** grounded light-and-shadow wording replaces "environmental elements/energy", crowd cues from the original prompt are kept through a cutaway rewrite, and back-to-back cutaways avoid repeating the same prop (`avoid_prop_ids`).
- **Planning prompts (`BIBLE_SYSTEM`, `SHOTS_SYSTEM`, `#203`):** plain pages instead of "abstract shapes" on books and paper, grounded footing beside railings and parapets, no extra prop-carrying figure at the lead's shoulder in close shots, and set progression that follows chapters.
- **QC rubrics (`qc/video.py`, `qc/vision.py`, `#203`):** natural fades and dissolves to darkness count as intentional darkening. Forensic checks now flag impossible footing on narrow railings, liquid streams on faces, and miniature or floating props fused to a shoulder. Smiles on solemn, grave, or resolute shots lower `spec_match`.
- **Manual redos (`retry.py`, `#203`):** the synthetic "Regenerate video clip per reviewer request." note no longer counts as a directive, so a manual prompt edit runs as written with a new seed instead of an unrequested rewrite.
- **Approving exhausted assets (`review/policy.py`, `#203`):** approving an `EXHAUSTED` still or video now sets `accepted_by_reviewer`.

## [2.1.0] - 2026-12-19

Minor release: optional lock-free renders for host applications, enforced QC retry cost and edit limits, the Prompt Feedback Loop (pre-generation lint, two-pass repair, and privacy-safe quality telemetry), and planning, routing, and QC fixes. It is backwards compatible with `2.0.0`. Every new parameter defaults to the old behavior, and the only schema change is the new optional `Manifest.primary_character` field.

### Added

- **Optional lock-free renders (`api.py`, `project.py`, `generation/runner.py`, `generation/upscale.py`, `#199`):** `generate`, `regenerate_still`, `repair_still` and `upscale` accept a keyword-only `hold_project_lock` (default `True`, which keeps the old behavior). With `hold_project_lock=False`, the writer lock is held only for short manifest reads and merges, so prompt edits, approvals and renders of other shots can go ahead while GPU work runs. New `Project.acquire_run_lock(wait_seconds=...)` and `Project.merge_shot_updates(...)` reload the newest manifest and write back only the shot fields a run changed (`compute_shot_field_diff`). A shot id can never be renamed through a merge. An upscale finished for a take that is no longer selected is thrown away, unless the manifest still points at that file. See "Lock-free renders" in `docs/library.md` for what the host must coordinate in this mode.
- **Prompt Feedback Loop (`planning/prompt_lint.py`, `planning/prompt_repair.py`, `planning/telemetry.py`, `#195`):** one pre-generation prompt lint that checks typed `ShotSpec` values first (lip-sync framing, face visibility, and mouth-state conflicts, close-up lower-body trespass, low vocal coverage, and grammar left behind by the sanitizer). Repair runs in two passes. Pass A is deterministic and uses no LLM tokens. Pass B is a single LLM rewrite limited by `planning.llm_repair_budget`, with per-shot rollback. Quality telemetry (`PromptQualityEvent`, delivered through the optional `prompt_event_sink`) carries no personal data: only allowlisted enums, slugs, and numbers. Generation emits `clamp`, `qc_retry`, and `routing_error` events.
- **Canary ship gate and OSS boundary check (`scripts/verify_prompt_candidate.py`, `bench/prompt_snapshots.py`, `scripts/check_oss_model_agnostic.py`, `#195`):** a static 15-song canary lint plus a multi-seed rubric gate that accounts for seed noise. CI now fails if vendor or model names appear in OSS core modules.
- **Attempt cost callback (`api.py`, `generation/runner.py`, `#196`):** optional `attempt_cost_estimator` on `generate`, `regenerate_still`, and `repair_still`, so hosts can report real per-attempt `cost_delta_usd` in retry telemetry without any pricing logic in OSS core.
- **Persisted primary character (`models.py`, `schemas/manifest.schema.json`, `#193`):** the optional `Manifest.primary_character` field keeps the lead vocalist first in `characters` even after a storage layer reorders JSON keys (for example `JSONB` or `sort_keys=True`). Older manifests fall back to the previous behavior.
- **New lint and repair checks (`#195`, `#196`):** `plate_unrequested_vehicle_injection`, `broll_names_unbound_character` (Pass A promotes the shot to a mouth-locked performance shot with the declared cast), `bible_character_invariant_contains_hero_prop`, `analysis_untranscribed_vocal_gap`, `sheet_missing_hands_free_closeup_cue`, `bible_set_description_contains_people`, `wardrobe_look_mismatch` (fixed automatically in Pass A), and `closeup_waist_prop_clash`.

### Fixed

- **QC retry cost cap and structural edit limits now enforced (`retry.py`, `generation/runner.py`, `#200`):** `retry.max_qc_cost_per_shot_usd` is now checked before every autonomous QC retry, using the host `attempt_cost_estimator` and the saved `Shot.qc_retry_cost_usd`. This covers new seeds, prompt rewrites, param changes, profile escalations, automatic still restarts, and lip-sync/cutaway fallbacks. A capped asset ends with `exhausted_reason="qc_cost_limit"`. First renders, renders retried after an infrastructure error, and explicit human redos are exempt. Autonomous prompt rewrites now count toward `max_edits_per_field` (default 2) and `max_qc_retries_per_shot`, and repeated rewrites are blocked by fingerprint; once over budget, the retry uses a new seed instead. Resumed runs no longer report earlier spend twice. With no cost estimator nothing is spent, so the cost cap never triggers.
- **Cutaway rescue crash (`api.py`, `comfy/router.py`, `generation/runner.py`, `#194`):** video-only runs load the text-to-image workflow whenever lip-sync cutaway rescue can need it. The router never sends a still without a sketch to an edit-only profile that requires `reference_image`. A cutaway fallback that can't be rendered now rolls back cleanly instead of crashing the run. Sketch paths are checked for traversal.
- **Close-up framing and crowd cloning (`planning/renderer.py`, `generation/runner.py`, `#194`):** close-up singer shots that also describe lower-body staging get tighter framing, and props are dropped on retries after an undersized face-framing failure. Background figures are told to dress differently from the referenced lead.
- **Lip-sync on segments with no lyrics (`planning/segmenter.py`, `#194`):** a segment with no lyrics stays lip-sync only when a sustained aligned vocal line covers enough of the window. Brief vocal tails become performance shots.
- **Stationary lip-sync motion sanitizer (`planning/prompts.py`, `#193`):** fixed word-boundary corruption, misspelled `stride` forms, and noun uses such as "walking pace". Full locomotion phrases are removed without leaving noun fragments behind, and a duplicate locked-off-camera suffix is no longer added.
- **Plates, sheets, and wardrobe (`planning/prompts.py`, `#195`, `#196`):** vehicle wording appears only on sets that actually contain vehicles. Location plates stay free of active people and crowds. Turnaround sheets require a hands-free head-and-shoulders portrait. Doubled periods are gone.
- **Cast kept in shots (`planning/planner.py`, `#198`):** cast members referred to by a unique role title (such as "the violinist"), by a pronoun of the other gender, or by group cues ("all three", "side by side") are no longer dropped from `shot.characters`. Negated mentions ("without the violinist") no longer add a character.
- **Recovering vocals Whisper missed (`audio/lyrics.py`, `#195`):** vocal spans of 8 seconds or more with no transcript get a bounded recovery pass.
- **QC adjustments (`qc/image.py`, `qc/vision.py`, `#196`):** smaller faces are accepted on medium close-ups with declared props only when Vision QC scores them highly. Face framing is skipped on deliberate lower-body detail shots. In video Vision QC, hand placement, garment closure, and background crowd state that come from the first frame no longer count as hard failures.
- **Preflight coverage stopwords (`generation/preflight.py`, `#194`, `#195`):** body parts, crowd formations, locomotion nouns, and abstract mood words no longer get flagged as missing props.

### Changed

- **v2.0 planning invariants (`planning/planner.py`, `planning/prompts.py`, `models.py`, `#193`):** tighter structured-reply schema descriptions (one locked age, one lighting state, one camera vantage per set) and a compact, genre-neutral `BIBLE_SYSTEM`.
- **Documentation (`docs/`, `#197`, `#199`):** architecture, pipeline/QC, library, and workflow docs now cover the v2.0 compiler, the feedback loop, host hooks, `prompt_dialect`, and lock-free renders.

## [2.0.0] - 2026-12-18

Major release introducing the typed **Prompt Pipeline v2.0** compiler (`Decide -> Resolve -> Render`, Manifest Schema v2) and removing commercial pricing, licensing, and cost-tier policy gating from the OSS core.

### Breaking Changes

- **Prompt Pipeline v2.0 & Manifest Schema v2 (`MANIFEST_SCHEMA_VERSION = 2`, `#190`):** replaced legacy regex-stacked prompt assembly with the structured `ShotSpec` -> `resolver.py` -> `renderer.py` compiler. Manifests are written as `schema_version = 2` (v1 manifests remain readable via `SUPPORTED_MANIFEST_SCHEMA_VERSIONS = (1, 2)` and the legacy fallback path). Removed dead modules `planning/world_state.py` and `planning/multicut.py` and superseded legacy prompt sanitizer helpers.
- **Removed commercial licensing and cost-tier gating from OSS core (`comfy/profiles.py`, `comfy/router.py`, `config.py`, `bench/`, `cli.py`, `#191`):** removed `LicenseSpec`, `cost_tier`, commercial-use / territory / revenue-cap policy fields, and cost-tier routing flags from OSS models, CLI, and `mvd bench`. Pre-2.0 `.bindings.json` / profile metadata containing `profile.license` or `resources.cost_tier` is automatically migrated into `profile.extensions` with a deprecation warning (and removed `policy` gating keys are dropped with a warning) so host applications can evaluate them via `ProfileFilterHook`.

### Added

- **Typed Prompt Compiler (`planning/resolver.py`, `planning/renderer.py`, `models.py`, `#190`):** introduced hybrid `ShotSpec`, `RawPromptOverride`, `RuleProposal`, `ClampRecord`, per-set `is_exterior`/`lighting`, `VisualBible.{is_realistic_style, lighting_polarity, section_rules}`, Tier 0 non-overridable hard constraints (content safety across all resolved fields, model capability clamps, and lip-sync framing/mouth floors), budgeted structural QC retries (per-field, per-shot, and anti-oscillation guards), `cacheable=True` LLM prefix blocks, and regenerated `schemas/manifest.schema.json` + `examples/manifest.example.json`.
- **Static prompt linter and canary corpus (`bench/`, `#190`):** added the static prompt contradiction linter and a 15-song canary corpus for verifying prompt hygiene and regressions across genres.
- **Host profile filtering hook (`comfy/router.ProfileFilterHook`, `use_profile_filter`, `#191`):** added a `ContextVar`-scoped extension hook allowing host applications to inject custom profile eligibility filters without embedding commercial gating in OSS core.

### Changed

- **`latest` tag is now CI-gated (`#189`):** the "Update latest tag" workflow runs when CI completes for a push to `main` and moves `latest` to that commit only if the run passed, and only forward (a slower run for an older commit never rolls it back). `songfilm` and `songfilm-enterprise` install `mvdirector` from `latest`, so they only pick up green builds; new changes no longer need a release tag to reach them.
- **Bundled workflow templates (`templates/workflows/*.bindings.json`, `#190`, `#191`):** added declarative `prompt_dialect` metadata and removed commercial licensing/cost-tier fields from OSS templates.

### Fixed

- **Single-vantage sets, intact plates, and preflight coverage (`planning/planner.py`, `planning/prompts.py`, `generation/preflight.py`, `#188`):** enforced single-vantage sets and intact set plates, hardened stationary lip-sync and framing sanitizers, and refined preflight reference coverage.
- **Legacy manifest hardening and inanimate compound props (`planning/resolver.py`, `planning/renderer.py`, `planning/prompts.py`, `#190`):** preserved inanimate body-part compound props in cutaways, prevented appending locked-off camera clauses when legacy prose already specifies camera motion, kept sentence/word-boundary truncation intact, humanized raw schema enums, fixed prop articles, and expanded Tier 0 content safety screening across set, cast, prop, lyric, rule, and negative fields.
- **YAML recursion depth guard (`config.py`, `#191`):** preserved `safe_load_yaml`'s recursion depth guard for deeply nested YAML inputs.

## [1.17.1] - 2026-12-18

Stationary lip-sync, narrative-fidelity, and video-QC speed patch. It is backwards compatible with `1.17.0`: no API, `project.yaml`, or manifest schema changes.

### Added

- **Capability hydration at plan time (`comfy/router.hydrate_workflow_profile_capabilities`, `api.plan`, `#186`):** `mvd plan` loads `profile.capabilities` from the `.bindings.json` files referenced by `profiles` and `comfy.workflows`, so binding-level flags such as `supports_camera_motion: false` reach the planner without inline `project.yaml` capabilities. Loading is confined to `comfy.workflows_dir` (symlinks, control characters, and files over 2 MB are rejected).
- **Somber-vocal tone guard (`planning/prompts.is_somber_vocal_mood`, `generation/runner.py`, `qc/vision.py`, `#186`):** lip-sync shots on somber vocal sections get somber negative terms and a Vision QC tone check; locally negated smile/upbeat phrases are ignored and upbeat sections keep their joy.

### Changed

- **Bundled stationary lip-sync templates (`templates/workflows/{infinitetalk,latentsync,longcat_avatar,wan21_infinitetalk}_lipsync.bindings.json`, `#186`):** declare `supports_camera_motion: false`; `lipsync_duet` shots fall back to the `lipsync` profile capability.
- **Stationary lip-sync motion (`planning/prompts.constrain_stationary_lipsync_motion`, `#186`):** also rewrites camera retreats, trucking, pedestaling, strafing, and trailing locomotion path nouns; deduplicates breathing/head-movement clauses; keeps idiomatic gestures (`runs his fingers`) and negations within four words. Planner guidance moves walking/retreating tracking to `PERFORMANCE` shots and varies framing across consecutive stationary lip-sync shots.
- **Narrative and continuity fidelity (`planning/prompts.py`, `planning/planner.py`, `#186`):** concrete chronological/biographical environments and tactile artifacts are preserved; single lighting-state and accumulating-motif invariants; coherent wardrobe fastenings and jewelry; no hood priming on bareheaded cast sheets; derived plates keep parent `set_dressing`; cutaway rescues keep anonymous, face-free crowds when the beat calls for them; hands-only inserts inherit solo/uniform cast skin tone.
- **Video QC speed (`qc/syncnet.StableSyncNetScorer.prepare_visual_features`, `qc/video.py`, `#186`):** SyncNet face tracks and visual embeddings are computed once and reused across real and decoy audio shifts (about 4-5x faster CPU `qc_video`, identical scores).

### Fixed

- **Bridge anchors (`planning/scored_cutter.py`, `#186`):** inferred `[Bridge]` anchors are no longer cut.
- **Reference-coverage false positives (`generation/preflight.py`, `#186`):** camera-angle words (`frontal`, `head-on`, `oblique`, `straight-on`), compound garments (`overcoat` -> `coat`), and set-dressing items are recognized as declared.
- **Vanishing handheld props (`qc/vision.py`, `#186`):** Vision QC flags a handheld prop that disappears mid-shot.

## [1.17.0] - 2026-12-17

Planner, composer, and cutaway-rescue quality release. It is backwards compatible with `1.x`: the new workflow capability defaults on, and the manifest schema only gains optional `is_flashback` fields on `SectionBeat` and `Shot`.

### Added

- **Stationary lip-sync capability (`comfy/profiles.ProfileCapabilities.supports_camera_motion`, `planning/prompts.constrain_stationary_lipsync_motion`, `generation/runner.py`, `qc/vision.py`, `qc/video.py`, `#184`):** workflows can declare `profile.capabilities.supports_camera_motion: false` (default `true`). `LIPSYNC` shots routed to such a workflow are planned and composed as held-frame delivery (camera travel and locomotion clauses are rewritten grammatically, explicit negations are preserved), and Vision/Video QC waive `camera_move` and stripped locomotion checks for them.
- **Flashback-aware wardrobe continuity (`models.SectionBeat.is_flashback`, `models.Shot.is_flashback`, `planning/planner.py`, `#184`):** explicit `is_flashback`, `PaletteMode.MEMORY`, and flashback/memory cues allow monotonic wardrobe backtracking without resetting the present-day high-water mark.
- **Per-character wardrobe states (`ShotCreative.character_wardrobes`, `#184`):** every visible character advances its own wardrobe state, with a conservative prompt-text fallback.
- **Deterministic treatment rule-conflict repair (`planning/planner.find_treatment_rule_conflicts`, `planning/glitch_guard.py`, `#184`):** conflicting section beats are repaired without extra LLM calls on clean treatments; new glitch guards for subject dissolves, non-lip-sync singing/whispering, and phantom mirror reflections.

### Changed

- **Framing overrides (`planning/prompts.infer_opening_framing`, `planning/planner._reconcile_tight_framing_prompt`, `#184`):** modifier-wide forms (`one-point wide`, `low-angle wide`, `overhead wide`, ...) are recognized and rewritten with correct articles; hands-only/macro and distant/overhead/rear/silhouette staging is never overridden.
- **Prompt composer clarity (`planning/prompts.py`, `#182`):** clause-aware sentence trimming, larger identity-anchor budgets with untruncated pinned details, indefinite-article and dangling-word repair after scrubbing, per-shot style scoping (contradicting wide/tight, transition, and camera-motion style clauses are dropped for the shot), human-readable prop and character labels, plural/paired prop handling, and location-only reference roles on people-free shots.
- **Lyric-less lip-sync reconciliation (`planning/planner.reconcile_lyricless_lipsync_shot`, `#182`):** lyric-less `LIPSYNC` shots with no vocal overlap, closed-mouth/hum staging, or between-phrase breath pauses become mouth-locked `PERFORMANCE` shots (never reducing a track to zero lip-sync shots).
- **Hands-only and macro inserts (`planning/prompt_intent.py`, `generation/runner.py`, `#182`):** marked face-hidden, scrubbed of head/face details, and never bound to face/profile reference panels.
- **Cutaway rescue grounding (`planning/planner.apply_rule_based_cutaway`, `generation/runner.py`, `#183`):** rule-based and rescue b-roll cutaways are grounded in bible set dressing, section/recurring hero props, visual motifs, and section emotion with people/cast screening, cutaway-appropriate framing, and a typed, lossless rollback snapshot.
- **Vision QC wardrobe alignment (`qc/vision.py`, `#183`):** character, wardrobe, and pinned specifications follow the same framing and rear-view/hands-only scrubs as the render prompt.
- **Texture-only genre hints (`audio/genre.py`, `#183`):** texture words such as `cinematic`, `piano`, `808s`, or `riser` are a soft prior instead of forcing a genre at confidence `1.0`; non-finite tempos are ignored.

### Fixed

- **Lyric parsing (`audio/lyrics.py`, `#182`):** section tags wrapped across lines and chained tag-only lines (`[Drop] [Heavy Bass]`, `[whispered] [Bridge]`) parse correctly.
- **Beat words read as props (`planning/prompts.scrub_audio_arrangement_cues`, `#182`):** bare `on the snare/kick/hi-hat` becomes `on the beat` unless drums are visible.
- **Backing call-and-response is not a duet (`tuning._detect_vocal_mode`, `#182`):** `call-and-response backing/background/crowd vocals` beside a single-gender lead no longer switches the track into two-singer duet mode.

## [1.16.1] - 2026-12-16

Video QC parity and exposure-waiver patch release. It is backwards compatible with `1.x`, with no `project.yaml`, CLI, or manifest schema changes.

### Fixed

- **Silent-render lip-sync QC parity (`models.MOUTH_HIDDEN_VIDEO_ROLES`, `planning/prompts.shot_prompt_hides_mouth`, `comfy/router.py`, `qc/video.py`, `#180`):** `ProfileRouter` and `VideoQC` now share the same mouth-hidden role set (`MOUTH_HIDDEN_VIDEO_ROLES`) and active-prompt rear-view/silhouette check (`shot_prompt_hides_mouth`), so `LIPSYNC` shots deliberately rendered without vocal audio conditioning are no longer graded on lip-sync.
- **Moving-light exposure drift waiver (`qc/video.py`, `#180`):** `color_exposure_drift` now waives both darkening and brightening when the motion prompt describes a moving light fixture (both pre-nominal participles such as `"a swinging bare bulb"` and post-nominal subject verbs such as `"the lantern sways"`), while continuing to enforce exposure stability on fixed fixtures and subjects moving past or beneath stationary lights.

## [1.16.0] - 2026-12-16

Multi-take coverage and exact pre-upscale trimming release. It is backwards compatible with `1.x`: new `project.yaml` options default off, and the manifest schema only gains optional `Shot` fields.

### Added

- **Multi-take coverage (`planning/coverage.py`, `video.multi_take_coverage`, `#178`):** consolidates rapid-cut non-lipsync bursts (shots shorter than `video.multi_take_burst_threshold_seconds`, default `1.8`) in high-energy sections into 2-3 shared A/B/C coverage takes (wide / medium / close-up) capped at `video.multi_take_max_seconds` (defaults to `max_clip_seconds`), then intercuts them at assembly on the original beat-locked cut points with exact frame conservation. Narrative beats at or above `video.multi_take_solo_floor_seconds` (default `2.2`) and lip-sync shots stay 1:1. New optional `Shot.coverage_group` and `Shot.coverage_cut_times` fields record each group; explicit coverage groups are intercut even with `assembly_intercut` off or no analysis.

### Fixed

- **Exact pre-upscale trim windows (`assemble.plan_upscale_windows`, `#176`):** `upscale.trim_handles` now simulates the exact assembly edit (intercut sub-clips, mix-tail extension, beat-preserving xfade tail borrowing and cross-FPS sources) and keeps every played frame plus `trim_margin_frames`, instead of disabling trimming for intercut, non-cut transitions and `i2v_fps` projects. Assembly rebases intercut sub-clips onto the upscaled window and falls back to the untrimmed source only when a recorded window cannot cover the played span. Assembly and window planning share one intercut predicate, so coverage-group sub-clips never fall back to raw footage.
- **QC scoring (`qc/scoring.py`, `#177`):** a hard failure now caps the reported score just below `qc.pass_score` (including zero-weight hard checks such as `color_exposure_drift`), so failed clips never show a misleading 100%. Exposure-drift thresholds are tuned to stop flagging smooth low-key pans, and `best_attempt` ranks vision-verified attempts above `vision_fast_failed` ones.
- **LLM truncation recovery (`llm/base.py`, `#177`):** a reply cut off at a per-call `max_tokens` is retried once with a widened budget (4x, at least 8192, capped at the backend limit) before the single schema-correction retry. Vision QC calls now request 4096 tokens.
- **Video rewrite invariants (`retry.py`, `#177`):** rewrites carry hero-prop and opening-frame context, and add wardrobe, single-action and steady-framing invariants only for word-bounded wardrobe, extra-action and frame-clipping failures (the "mid-clip" wording of exposure issues no longer forces a locked camera).
- **Lip-sync recall (`#177`):** sparse Whisper word recall or mostly estimated lyric timing falls back to the raw vocal windows, the planner never converts the last lip-sync shot to an empty-scene B-roll, and the instrumental style cue is ignored when the track has sung lyrics.

## [1.15.0] - 2026-12-15

Remote local-QC release. It is backwards compatible with `1.x`, with no `project.yaml`, CLI, manifest schema or scoring changes. Without a bound executor, QC runs exactly as in `1.14.1`.

### Added

- **Remote local-QC execution hook (`qc/remote.py`, `#174`):** hosts can bind a `RemoteLocalQCExecutor` with `use_remote_local_qc()` so `ImageQC` and `VideoQC` hand their deterministic checks (dimensions, sharpness, face presence and framing, lip-sync, temporal, join continuity, plugin checks, and keyframe sampling) to an out-of-process worker. Vision QC and the retry loop stay on the host. Executors receive the in-memory `qc_config`/`video_config` (and `qc_check_plugins` for video) the gates were built with, so runtime overrides that never reach `project.yaml` still apply. `ImageQC.evaluate_local_checks()` and `VideoQC.evaluate_local_checks()` expose the same deterministic stage to the worker side.
- **Lazy local fallback:** with an executor bound, `build_quality_gates` does not load face, mouth or lip-sync models up front. When an executor returns `None`, the host loads them once (`LocalQCBackends`) and grades in-process, so no check is skipped. `QualityGates.close()` releases them. `IdentityReference` accepts `analyzer=None` and gains `bind_analyzer()`.

## [1.14.1] - 2026-12-15

Telemetry patch. It is backwards compatible with `1.x`, with no `project.yaml`, CLI, manifest schema or scoring changes.

### Added

- **Per-aspect direction-beat counts (`qc/vision.py`, `#172`):** `vision_spec` check metrics now include `beats_checked_<aspect>` and `beats_failed_<aspect>` for each aspect the judge checked (`camera_move`, `primary_action`, `gaze_or_pose`, `mouth_state`, `prop_or_framing`). Hosts can track per-aspect adherence, such as how often a requested camera move is judged missed, without parsing issue text. Calibration ignores every `beats_*` telemetry metric.

## [1.14.0] - 2026-12-15

Direction-adherence release. It is backwards compatible with `1.x`, with no `project.yaml`, CLI or manifest schema changes. Vision QC verdicts gain an optional `direction_beats` list, `vision_spec` check metrics may include `beats_checked` / `beats_missed` / `beats_reversed`, and `mvd bench qc` item verdicts record `vision_spec_raw` and beat telemetry. All of these are additive.

### Added

- **Structured per-beat direction adherence in Vision QC (`qc/vision.py`, `qc/common.py`, `#169`):** the still and video judge rubrics ask for up to four explicit commitments from the shot spec (`camera_move` on video only, `primary_action`, `gaze_or_pose`, `mouth_state`, `prop_or_framing`), each graded `matched` / `partial` / `missed` / `reversed`. A `missed` or `reversed` beat caps `vision_spec` just below its hard minimum, so a static camera on a requested dolly or an opposite action can no longer pass on a high overall score. `partial` and `matched` never fail. Malformed entries are dropped, beat text is sanitized and capped at 180 characters, and verdicts without beats behave exactly as before. `camera_move` beats are ignored on stills.
- **Direction beats in the Vision QC benchmark (`bench/vision_qc.py`, `calibrate.py`, `#169`):** `mvd bench qc` applies the same beat enforcement (failing beats fail the gate at any swept threshold), records `vision_spec_raw` alongside the capped `vision_spec`, and busts cached verdicts. Calibration ignores beat and defect-flag telemetry metrics.

### Changed

- **One camera move and one primary action for 2-4 s single takes (`planning/prompts.py`, `planning/glitch_guard.py`, `#170`):** `SHOTS_SYSTEM` and `VISUAL_SHOTS_SYSTEM` limit single-take clips of 4.0 s or less to at most one continuous camera move plus one primary action (roughly 20 to 38 words) with no timestamp splits. Timestamped sub-beats are reserved for clips of 4.5 s or more. The glitch guard's `multi_step_action_cramming` rule now covers clips up to 4.0 s and flags two or more chained steps, two or more timestamped sub-beats, or two distinct camera-move axes (push-in, pull-back, lateral/pan, vertical crane; negated moves ignored). `allow_cuts` montage shots stay exempt.

### Fixed

- **Moving lipsync shots no longer get a frozen-background lock (`planning/prompts.py`, `retry.py`, `#168`):** lipsync shots whose motion requests camera travel or subject locomotion get a continuity guard (no new intruders or cuts, natural perspective shift) instead of the static background lock. Background-drift retries on those shots use a moving-shot strict lock that bans intruders without confining motion to the face, and keep the `Strict background lock:` marker so model-limit escalation is unchanged. Negated requests ("no dolly", "never walking") and non-subject motion ("mascara runs", "darkness descends") do not count as travel.
- **Wider non-eye-level angle detection without set-dressing false positives (`planning/prompts.py`, `#168`):** seated/table/hip/waist-height vantages, compound angles ("high right three-quarter angle", "close view from slightly above") and `from slightly above/below` now suppress the eye-height anchor. Height words that describe set dressing ("street-level shopfronts", "knee-height boots", "waist-height railing") only count when tied to a camera noun or an at/from vantage.
- **Planning-only learned rules stay out of diffusion prompts (`planning/prompts.py`, `#168`):** lyric-translation and editorial cut-rhythm meta-rules in `learned_rules` are filtered out of per-shot still and motion prompts (`is_planning_only_learned_rule`). They still guide planning.

## [1.13.1] - 2026-12-15

Vision QC reliability release. It is backwards compatible with `1.x`, with no `project.yaml` or CLI changes. Manifests may now record `vision_spec` as a hard `vision unverified` failure (where it was `skipped` before) and `exhausted_reason: "vision_unverified"`. Both use existing fields.

### Fixed

- **Vision QC grades the prompt that was actually rendered (`qc/vision.py`, `#166`):** the shot spec sent to `VisionJudge` uses active `still.prompt_override` / `video.prompt_override` (whitespace-only overrides fall back to the planned prompt) for `First frame:`, `Action:`, framing inference, negative exclusions and the no-text audit, and adds sanitized single-line `Camera angle:` and `Look direction:` lines.
- **Transient provider spikes no longer turn vision checks off (`qc/common.py`, `#166`):** `429`, `502`, `503`, `504` and timeout errors are retried twice with jittered backoff inside each vision check and no longer count toward `MAX_UNAVAILABLE_IN_A_ROW`. Lasting failures still trip the breaker quickly: connection refused, rejected credentials, a missing model, and quota or billing exhaustion (`LLMQuotaError`).
- **Unverified shots never pass silently (`qc/common.py`, `retry.py`, `generation/runner.py`, `#166`):** when the vision model cannot check an asset, `vision_spec` is a hard failure with bounded single-line detail `vision unverified: <reason>` and `metrics.vision_unverified: 1.0`, not `skipped`. These failures never trigger in-place still repair, prompt rewrites, profile escalation, model-limit detection, frame-1 restarts, background-drift handling or benchmark failure tags. Only `qc.vision_enabled: false` and a model without image input still record vision checks as skipped.
- **No wasted generations once vision QC is off (`generation/runner.py`, `#166`):** after the judge disables itself for the run, an asset whose only hard failures are `vision unverified` goes straight to review (`exhausted_reason: "vision_unverified"`). It gets no further attempts, still restart or lip-sync fallback, because no new attempt could be verified.

## [1.13.0] - 2026-12-14

Memory-efficiency and host-integration release — fully backwards compatible with `1.x`; no manifest, `project.yaml` or CLI changes.

### Added

- **Injectable transcriber in `analyze()` (`#164`):** `mvdirector.api.analyze(..., transcriber=...)`, `analysis.analyze_project(project, *, transcriber=...)` and `lyrics.load_or_transcribe_words(project, *, transcriber=...)` accept any object implementing the `Transcriber` protocol. Hosts that run Whisper elsewhere (for example a GPU worker) can supply their own, and mvdirector then skips building the local `WhisperTranscriber` (and its auto-tune and lyrics-hint setup). Cached `word_timestamps` still take precedence, and the default (`None`) behaves exactly as before.

### Changed

- **Lower peak RAM in Stem Autopsy (`audio/stem_autopsy.py`, `#164`):** stems are held as `float32` (and STFTs as `complex64`) instead of `float64`/`complex128`, cross-stem bleed gating streams one stem's STFT at a time so only the compact power spectrograms stay resident, the HPSS fallback frees intermediates eagerly, per-stem clean buffers are released as soon as each analyzer finishes, and `librosa.yin` runs in frame-aligned chunks instead of one multi-GB autocorrelation matrix on full-length tracks. Event detection and frame alignment are unchanged; Butterworth band-splits still filter in `float64` for numerical stability.

## [1.12.0] - 2026-12-14

Lyric-transcription hardening release — fully backwards compatible with `1.x`. `WhisperTranscriber` gains an optional, on-by-default `vad_filter`; no manifest, `project.yaml` or CLI changes.

### Added

- **CLI alias & module entrypoint (`mvdirector` / `python -m mvdirector`, `#160`):** registered `mvdirector` alongside `mvd` in `[project.scripts]` and added `mvdirector.__main__` so `mvdirector --version` and `python -m mvdirector --version` work out of the box.
- **Song-agnostic Whisper hallucination filter (`audio/lyrics.py`, `filter_hallucinated_segments`, `#162`):** drops zero/near-zero-duration ghost segments, segments with `no_speech_prob >= 0.80` and `avg_logprob <= -1.0`, and degenerate cross-segment decoding loops (3+ identical consecutive segments containing a sub-150 ms burst or mostly non-speech, or 4+ rapid one/two-word fragments). Legitimate repeated hooks with real timing and confidence are preserved. The function is public so hosts that run Whisper elsewhere (for example a GPU worker) can apply the same filter to their own segments.

### Changed

- **Silero VAD in `WhisperTranscriber` (`vad_filter=True` by default, `#162`):** transcription passes `vad_filter` with `min_silence_duration_ms=500` when the installed `faster-whisper` supports it, which stops Whisper inventing lyrics over silence and fading percussion. If the VAD backend is unavailable at runtime the transcriber logs a warning and retries once without VAD. Pass `vad_filter=False` to restore the previous behaviour.

## [1.11.0] - 2026-12-14

Two-phase planning release — fully backwards compatible with `1.x`; `plan()` defaults to `phase="full"`.

### Added

- Two-phase planning: `mvdirector.api.plan(..., phase="treatment" | "shots" | "full")` plus the `plan_treatment` and `plan_shots_from_treatment` helpers. A host can draft the Visual Bible, story arc, cast and sets first, let the user edit them, then direct shots from the edited treatment. `phase="full"` (the default) and `build_manifest` behave as before; `phase="shots"` requires an existing treatment manifest, and non-`full` phases are rejected in mix mode.

## [1.10.0] - 2026-12-14

Filmmaking-director release: in-place plate edits, 180-degree shot/reverse-shot continuity, persistent set dressing, previz still framing, BT.709 color tagging and planning-milestone interpretation — fully backwards compatible with `1.x`. New manifest fields are optional with empty defaults, so existing `schema_version` `1` manifests load unchanged.

### Added

- **In-place location plate editing (`generation/plates.py`, `api.edit_plate`, `mvd plates edit`, `mvd_edit_plate`, `#155`):** edit a locked set plate, or one turnaround panel (`wide`/`reverse`/`side`/`detail`), with a targeted instruction while keeping framing, architecture, lighting and film stock. Optional `mask`/`markup` images are bound when the `still` workflow accepts them (a dropped mask is logged).
- **180-degree eyeline and over-the-shoulder continuity (`models.py`, `planning/planner.py`, `#155`):** optional `Shot.look_direction` (`screen_left`/`screen_right`/`camera`) and `Shot.ots_shoulder` (`left`/`right`). The planner auto-repairs `camera_side` flips on multi-character cuts, matching eyelines on alternating solo reverse shots and OTS shoulder flips, and the repaired values are written into still prompts and previz planning context.
- **Persistent set dressing (`SetDesign.set_dressing`, `#155`):** static environmental items baked into the location plate, kept separate from interactive hero `props`; missing items are added to plate prompts.
- **Previz still framing (`Shot.previz_frame`, `#155`):** previz renders and `lock_previz` save a frame-0 keyframe that guides still framing when no manual `sketch_image` is attached; the stand-in mapping is used as sketch guidance only when that frame is actually bound.
- **Interpretation in the `treatment_cast` planning milestone (`planning/planner.py`):** the payload passed to `on_milestone` now carries an optional `interpretation` object with the song's meaning, tone, music feel, visual motifs, lyric/music friction, anchor lines, napkin motif, literal traps and per-section beats (section, emotion, story function, visual beat, camera energy). Strings are trimmed and blank entries dropped. The key is left out when there is no interpretation or every field is empty. Existing keys are unchanged.

### Changed

- **Explicit SDR BT.709 color (`media.py`, `assemble.py`, `mix_assemble.py`):** every encode (`libx264`, `h264_nvenc`, `h264_videotoolbox`, mix renders, rescaled and silent-audio copies) now writes limited-range BT.709 VUI tags (`color_range`, `colorspace`, `color_primaries`, `color_trc`), so players and platforms no longer guess the matrix. Color grades and masked recolors convert back from RGB with the BT.709 matrix instead of swscale's BT.601 default, which shifted hues on HD output. Untagged video sources are read as BT.709 so their pixels are unchanged. Sources tagged with another matrix (for example BT.601) are converted to BT.709. Rescaled copies cached by `with_size` are rebuilt once.

### Fixed

- **Age-aware skin realism (`planning/age.py`):** era styling such as "70s shag haircut", "'80s hair" or "60s beehive" no longer marks a character as mature (which selected aged-skin realism wording for young faces). A decade counts as an age only when qualified ("late 30s"), possessed ("in her 40s") or naming a person ("40s woman"); a bare decade in the explicit `age` field still counts. "Senior in high school" no longer reads as mature. Bare-age matching is now linear on long whitespace runs (it took tens of seconds before).
- **Background-drift classification (`retry.py`):** face and mouth QC wording ("mouth appears closed while the person sings", "unexpected mouth motion") is no longer classified as background drift, which skipped the lip-sync fallback, surfaced a wrong "Model Limit" explanation and added a strict-background-lock clause to the retry prompt.
- **Glitch-guard report (`planning/glitch_guard.py`):** shots whose prose was rewritten are no longer re-linted against the planner's stale `prompt_labels`, so fixed shots stop appearing in `remaining_findings`.
- **Still rejection (`review/policy.py`):** rejecting a still resets `still_restarts`, as `regenerate_still` and video rejections already do, so the new still can use its own automatic restart.

## [1.9.1] - 2026-12-11

Still-restart review routing and exposure-drift QC fix release — fully backwards compatible with `1.x`. Manifest and analysis schemas (`schema_version` `1`) and configuration are unchanged.

### Fixed

- **Still restarts no longer strand videos or override reviewers (`generation/runner.py`, `#147`):**
  - A reviewer-accepted still is never auto-restarted, including on `vision_character` failures.
  - When an automatic still restart is blocked for a lasting reason (attempts used up or a model limit) and no earlier still passed QC, the still is marked `exhausted` and the shot goes to review instead of staying `pending` forever. Failed stills are never auto-passed; a repeated identical error stays pending for the next run.
- **Exposure-drift QC (`qc/video.py`, `qc/continuity.py`, `#147`):**
  - Intentional-lighting waivers read only the motion prompt, are directional (darkening vs brightening), and count only change phrasing ("the sun sets", "the lights dim"), so scene words such as "a dim hallway", "at sunset" or "lens flares" no longer disable the check and an unrequested blowout is caught alongside an intentional fade. Strobe, flicker and lightning waive blowout only.
  - A relative low-key check catches dark scenes collapsing to black, which an absolute 0.22 luma drop cannot reach.
- **Literal lighting verbs (`planning/prompts.py`, `#147`):** shot planners ask for "switches on" / "brightens" rather than "ignites" / "fires up", which video models render as flames or beams.

## [1.9.0] - 2026-12-11

Prompt-contradiction guards, short-clip handle trimming, and 180-degree camera continuity release — fully backwards compatible with `1.x`. Manifest and analysis schemas (`schema_version` `1`) are unchanged; `PlanningConfig` gains optional `audit_composed_prompts` (default `off`).

### Added

- **Resolved prompt intents & self-describing clauses (`planning/prompt_intent.py`, `planning/prompts.py`):**
  - `resolve_still_intent` / `resolve_motion_intent` resolve framing, face visibility, camera behaviour, cut mode and mouth state once per shot with explicit precedence; every composer clause reads from them and declares what it asserts, and `find_clause_conflicts` reports any disagreement. `compose_still_clauses` / `compose_motion_clauses` expose the tagged clauses; `compose_still_prompt` / `compose_motion_prompt` keep their signatures.
- **Planner prompt self-labels (`planning/planner.py`, `planning/glitch_guard.py`):**
  - Shot direction replies may include optional `prompt_labels` (`still_framing`, `face_visible`, `camera`). `lint_shot_intent` feeds the glitch guard's targeted rewrite when prose disagrees with the plan: lip-sync stills staged with the face hidden (backlit silhouettes stay supported), framing labels two or more scale steps from the composed framing, and camera wording the composer would read the other way. `rewrite_flagged_shots` is now a reusable helper.
- **Composed-prompt audit (`planning/prompt_audit.py`, `config.py`):**
  - New `planning.audit_composed_prompts` (`off` default, `log`, `rewrite`; a YAML `on`/`yes` means `log`). The planner LLM extracts verbatim framing/face/camera/cut/mouth claims from each composed prompt; code drops claims not found in the prompt, flags axes with two values, logs composer-only conflicts as composer bugs, and (in `rewrite`) sends prose-caused conflicts to the targeted rewrite.

- **180-degree line-of-action continuity (`planning/planner.py`, `planning/previz.py`, `generation/previz.py`, `#148`):**
  - The shot-direction prompt asks for camera-side continuity on multi-character shot/reverse-shot coverage, `check_axis_continuity` warns when adjacent shots in the same setting that share two or more characters flip `camera_side` between `left` and `right` without a `center` or wide bridge, and previz planning receives the previous same-setting shot's camera (angle, side, end eye/look-at) to stay on one side of the axis.
- **Pacing-aware motion direction (`planning/prompts.py`, `#148`):**
  - Rapid cuts (under 1.5 s) keep camera motion restrained while sweeping moves are reserved for longer holds, sustained performance holds get grounded below-the-chin physical business, and rewrites of wooden or frozen acting add one concrete micro-action.

### Changed

- **Short hard-cut handles (`planning/planner.py`, `#148`):**
  - Shots shorter than 1.5 s that cut in and out on a hard cut keep a scaled head handle (15% of the shot, minimum 0.1 s) and no tail handle, so they no longer render full handles of throwaway frames; `blend`, `flash` and `whip` transitions keep the full `video.handle_seconds` on their active side.
- **Distant and silhouette reference notes (`planning/prompts.py`, `#148`):**
  - Distant wide shots place the character very small and deep in the scene in silhouette, profile or shadow; distant and silhouette shots describe face references as head shape and hair; plated corridors, tunnels and alleys orient the subject along the space's depth axis.

### Fixed

- **Young singers rendering older (`planning/age.py`, `planning/prompts.py`, `qc/vision.py`):**
  - Characters gain an optional `age` field, and an age band (from `age`, else age cues in `appearance`) now selects skin-realism wording. Reference sheets no longer ask every face for "maximum pore detail" and "uneven tone", the skin sanitizer maps glossy-skin words to fresh, clear wording for youth-band leads instead of "matte/textured/dry", and the clean-slate rewrite example and vision QC no longer treat fresh young skin as a defect. `manifest.schema.json` gains the optional field.
- **LLM ping cache (`llm/check.py`):**
  - Clients without a model, URL or provider are no longer cached by `id()`; a new client reusing a garbage-collected client's address could skip its pre-run ping.
- **Test-suite flakiness:**
  - Timing-sensitive tests use CPU time, rendezvous-based overlap, server-state polling and fake clocks instead of tight wall-clock limits and fixed sleeps.
- **Contradictory composed prompts:**
  - Motion: shots with active `internal_cuts` but `allow_cuts: false` no longer also receive the locked-camera or continuous-drift single-take clause; attached previz suppresses the injected b-roll drift.
  - Still: lip-sync shots no longer combine "Face clearly visible" with silhouette/distant face-hiding clauses; medium dance shots get a full-body scale note instead of "waist-up or knee-up"; rear-view face references describe head shape and hair rather than close-up facial features.
  - The shot-direction system prompts no longer demand a single continuous take on every shot while montage mode allows `allow_cuts=true`.

## [1.8.1] - 2026-12-11

Prompt and QC hygiene, Stage 5 assembly reliability, lip-sync background locking, and Mix HUD sizing/persistence release — fully backwards compatible with `1.x`. Manifest and analysis schemas (`schema_version` `1`) are unchanged; `MixHudConfig` gains optional `display_seconds` (default `8.0`).

### Changed

- **Director-guidance isolation in track profiling & analysis (`tuning.py`, `#142`):**
  - Excludes `# Director Guidance` and `# Style Reference Images` sections in `style.md` from `musical_style_text()` (mirroring `Visual direction:` and `Never show:`) so visual briefs cannot shift detected vocal mode, language, rap/drop cues, meter, or genre. Exposes `ANALYSIS_IGNORES_DIRECTOR_GUIDANCE` so callers can key analysis caches on `musical_style_text(style_md)`.
- **Scoped particulate prompting & raised video QC floors (`config.py`, `planning/prompts.py`, `#143`):**
  - Raises `VideoQCConfig.vision_hard_min` default to `0.70` and `vision_character_hard_min` default to `0.65`, removes unnecessary default smoke/haze wording, and scopes particulate clauses in global style to shots and sets that call for them.
- **Continuous mix joins & vocal lip-sync role routing (`config.py`, `comfy/router.py`, `assemble.py`, `#144`):**
  - Sets `MixConfig.chapter_fade_seconds` default to `0.0` so chapter boundaries do not dip to black by default, remaps `MULTI_REF_PERFORMANCE` singing shots with isolated vocal audio to `VOCAL_LIPSYNC_CLOSEUP`, excludes `audio_source: "mix"` profiles from vocal-isolated lip-sync, and omits `-shortest` when the assembled video timeline already covers audio duration.

### Fixed

- **Style-aware previz motion phrasing (`planning/prompts.py`, `#141`):** Replaces hardcoded realistic-texture wording in previz motion prompts with style-aware surface phrasing (`is_realistic_style`) and expands non-realistic style patterns.
- **Stage 5 draft assembly, CFR timebase & splice-click QA (`assemble.py`, `audio/broadcast_qa.py`, `mix_assemble.py`, `api.py`, `#144`):** Hardens draft assembly reliability and constant-frame-rate conformance, restricts unguided splice-click detection to avoid false positives on percussive transients, and limits mix audio click QA to actual chapter boundary joins.
- **Lip-sync background-lock retries & vocal-demotion guards (`planning/prompts.py`, `retry.py`, `generation/runner.py`, `#145`):**
  - Appends `LIPSYNC_BACKGROUND_LOCK` to single-take lip-sync shots without explicit background activity, distinguishes `background_drift` from `lipsync_tracking` failures to inject `LIPSYNC_STRICT_BACKGROUND_LOCK` on prompt rewrites, detects persistent background-drift `model_limit` exhaustion, and prevents vocal-to-broll demotion on background-drift failures.
- **Content-fit Mix HUD & timed intro fade (`mix_assemble.py`, `config.py`, `#145`):**
  - Sizes Mix HUD pills to measured `meta_line` and `title_line` widths (capped at `36%` frame width instead of forcing a `36%` minimum) and adds `MixHudConfig.display_seconds` (default `8.0`, `null`/`0` for persistent) driving per-chapter FFmpeg alpha fade-in/fade-out and `enable` windows on both card and spectrum overlays.

## [1.8.0] - 2026-12-10

Pipeline reliability, turnaround splitting, reference routing, Vision QC calibration, and customer-choice model-limit handling release — fully backwards compatible with `1.x`. Manifests from `1.0.0`–`1.7.1` load unchanged (`schema_version` `1`); `manifest.json` gains optional additive fields (`AssetState.exhausted_reason`, `AssetState.model_limit`, `ModelLimitInfo`) with `null` defaults, so builds older than `1.8.0` cannot read manifests carrying populated `model_limit` metadata.

### Added

- **Customer-choice model-limit detection (`models.py`, `retry.py`, `generation/runner.py`, `review/policy.py`, `schemas/manifest.schema.json`, `#139`):**
  - Detects persistent generator capability limits early across repeated identical defects or multi-constraint exhaustion, stops burning automatic retries, and persists structured `ModelLimitInfo` (`category`, `label`, `explanation`, `suggested_fixes`) on `AssetState` for customer-chosen resolution rather than silent automatic workarounds.
  - Clears `exhausted_reason` and `model_limit` on `review_policy.accept_still()` and integrates `_detect_model_limit` into `_still_restart_blocked`.
- **Gutter-aware turnaround splitting, validated panel bounds & `force_end_frame` (`generation/reference.py`, `api.py`, `#139`):**
  - Adds seam/gutter detection (`detect_gutters`), explicit `panel_bounds`, and validated `inset` (`[0.0, 0.5)`) to `split_sheet()` and `lock_reference()`, validating inputs atomically before overwriting saved sheets.
  - Adds `force_end_frame` (`api.py`) so callers can explicitly regenerate FLF2V target end-frames even when an earlier end-frame path is already set.
- **Generalized wardrobe hygiene & `AssetKind`-scoped preflight (`planning/prompts.py`, `planning/planner.py`, `generation/preflight.py`, `#139`):**
  - Adds `sanitize_wardrobe_description()` to strip scene-specific action/setting phrasing and control/format characters from reusable character wardrobe descriptions.
  - Scopes workflow preflight and escalation validation strictly by `AssetKind` so image-only or video-only stages do not fail on unrelated workflows.

### Changed

- **Vision QC calibration & shot-type reference routing (`config.py`, `qc/vision.py`, `qc/image.py`, `generation/runner.py`, `#139`):**
  - Calibrates `ImageQCConfig.vision_spec_hard_min` default to `0.70`, adds plural-duplication, misplaced-prop, and physical-grounding auditing cues in blind Vision QC, context-gates `face_framing` hard failures on distant wide shots (including rewritten `prompt_override` cues), down-weights front-lit turnaround references on dark silhouettes, and honors `ShotType.shows_singer` when routing character references.

### Fixed

- **Parallel worker `ContextVar` propagation (`generation/runner.py`, `generation/candidates.py`, `generation/plates.py`, `generation/upscale.py`, `#139`):** Copies caller `contextvars` into GPU, QC, candidate, set-plate, and upscale worker pools so request-scoped provider and billing context stays intact across threads.
- **Wedged still-restart recovery, `supersede` guards & deferred `repair_still` (`generation/runner.py`, `api.py`, `review/policy.py`, `#139`):** Recovers shots wedged in `still_restart`, prevents explicit `recreate` / sketch reset / video-reject discards from resurrecting superseded stills, and preserves `api.repair_still()` after a deferred still rejection (`ReviewDecision.REJECTED`).
- **Safety refusal matching & motion-prompt scrub performance (`retry.py`, `planning/prompts.py`, `#139`):** Broadens `content_policy_violation` refusal matching and precompiles/fast-guards motion-prompt scrub regexes to avoid quadratic latency on long prompts.

## [1.7.1] - 2026-12-10

Video QC sampling hardening and multi-step profile escalation release — fully backwards compatible with `1.x`.

### Added

- **Multi-step profile escalation chains & exhaustion signaling (`config.py`, `retry.py`, `generation/runner.py`, `#137`):**
  - Adds `ProfileEscalationRule.exhaust_after_chain` (default `false`) and `is_escalation_chain_exhausted()` so multi-step fallback ladders advance cleanly across ordered target profiles on repeated QC failures and stop once every eligible target profile has been attempted.
  - Adds `is_content_refusal_error()` and refusal-aware `select_escalation_profile()` routing so provider safety/content refusals immediately advance to the next eligible fallback profile instead of burning retries on the refusing backend.

### Fixed

- **Anomaly-anchored video QC sampling & smooth-pan chroma guard (`qc/continuity.py`, `qc/video.py`, `#137`):** Anchors video QC frame sampling around p25 anomaly windows and prevents false-positive color/exposure drift rejections during smooth camera pans.

## [1.7.0] - 2026-12-09

Motion quality & video QC hardening, beat-timestamped multi-cut shot blocks, prompt-budget compaction, live planning milestone callbacks, AI video glitch guard, and pipeline reliability release — fully backwards compatible with `1.x`. Manifests from `1.0.0`–`1.6.0` load unchanged (`schema_version` `1`); `manifest.json` gains an optional additive field with a safe default (`Shot.internal_cuts` / `SubCutBlock`), so builds older than `1.7.0` cannot read manifests carrying non-empty `internal_cuts`.

### Added

- **Deterministic motion smoothness, color/exposure drift, and silent-mouth-leak video QC (`qc/continuity.py`, `qc/video.py`, `qc/vision.py`, `retry.py`, `config.py`, `#135`):**
  - Adds `measure_motion_smoothness` (~10 Hz global + central-ROI FFT phase-correlation velocity reversal and jerk scoring, bounded `<= 60` sampled frames) and `measure_color_exposure_drift` (Rec.709 exposure crush, highlight blowout, step-jump, and chromaticity shift vs. Frame 1), plus `_mouth_leak_check` reusing `MouthTracker.track()` with finite-sample filtering on silent/non-lipsync close-ups.
  - Guards all three checks against intentional dance sequences, multi-cut montages, intentional fades/strobes, intentional rhythmic oscillations, rear/silhouette views, and intentional laughs/gasps; registers `motion_smoothness`, `color_exposure_drift`, and `mouth_leak` in `_PROMPT_FAILURE_CHECKS`.
  - Adds `video.auto_end_frame_high_drift` (default `true`) and `is_high_drift_flf2v_candidate()` so high-drift locomotion, wide, rear, and travel shots automatically synthesize anchored FLF2V end-frames when `video.auto_generate_end_frames` is enabled; adds grounded single-arc motion cues, calibrated calm vocal cues, affirmative static-camera lock phrasing, and broadened Vision QC / Frame-1 defect auditing.
- **Model-agnostic beat-timestamped multi-cut shot blocks (`models.py`, `planning/`, `profiles/`, `qc/`, `#134`):** Adds `SubCutBlock` / `Shot.internal_cuts` for declarative beat-aligned multi-cut sequences within single video generation blocks.
- **Live planning milestone callbacks (`planning/`, `api.py`, `#131`):** Emits model-agnostic live milestone callbacks throughout planning so external UIs and orchestrators can stream structured planning progress.
- **2-layer AI video glitch guard (`planning/`, `qc/`, `#127`):** Adds deterministic glitch-risk detection paired with selective batched LLM rewrites for shots prone to visual artifacts.
- **Prompt budget compaction, parallel plates, QC gating, repair/infra retry routing, and stem-pack mix detection (`planning/prompts.py`, `generation/runner.py`, `generation/plates.py`, `qc/`, `retry.py`, `#129`):** Compacts reference boilerplate to preserve action/pose/prop budget, separates transient infra/worker retry budgets (`_infra_retry_budget_exhausted`) from visual QC attempts, deduplicates affirmative repair hints, routes structural vs. localized retries cleanly, parallelizes set-plate generation, and detects multi-stem mix archives.
- **Genre directing grammar, age-calibrated appearance, phrase-aligned vocal cuts, and expressive singing cues (`planning/`, `#125`):** Integrates genre-specific cinematography grammar, age-calibrated character descriptions, phrase-aligned vocal cut timing, and expressive vocal direction.
- **Stylized pop-art aesthetic support (`qc/`, `planning/`, `#126`):** Allows intentional plastic-doll, dollhouse, and hyper-glossy pop-art aesthetics without tripping realism QC false positives.

### Fixed

- **Voice mapping, empty-scene lipsync guard, non-audio rescue guard, and MPS concurrency lock (`planning/planner.py`, `comfy/router.py`, `generation/runner.py`, `qc/syncnet.py`, `#133`):** Hardens multi-voice character mapping, blocks lip-sync routing on uninhabited scenes, prevents non-audio video rescue on audio-driven shots, and serializes Apple Silicon MPS calls cleanly.
- **Generalized motion-prompt hygiene (`planning/prompts.py`, `#132`):** Cleans audio cues, emissive-eye artifacts, lip-sync conflicts, short-clip pacing, and uninhabited B-roll motion drift in composed motion prompts.
- **Framing contradiction checks, plural silhouettes, distant-in-frame, and non-facial lipsync guards (`planning/`, `qc/`, `#130`, `#124`):** Generalizes framing contradiction reconciliation across non-wide shots, adds proactive no-text blank-surface cues and static-clip motion hygiene, and guards plural silhouettes, distant subjects, and non-facial lip-sync shots against false-positive QC retries.
- **Upscale source-FPS preservation (`generation/upscale.py`, `#123`):** Preserves source clip frame rate across spatial upscaling to eliminate tail-freeze stutter.
- **CI runner modernization (`ci.yml`, `#128`):** Upgrades GitHub Actions workflows to Node.js 24, fixes `uv` cache globbing, and adds explicit job timeouts.

## [1.6.0] - 2026-12-08

Self-healing pipeline, full-body dance framing & opt-in FLF2V end-frame generation, unified framing reconciliation, turnaround-sheet QC, and concurrency reliability release — fully backwards compatible with `1.x`. No manifest schema changes beyond `1.5.0` (`schema_version` `1`); manifests from `1.0.0`–`1.5.0` load unchanged.

### Added

- **Full-body dance framing guidance & opt-in auto 2-keyframe FLF2V end-frame generation (`video.auto_generate_end_frames`, `planning/prompts.py`, `generation/runner.py`, `api.py`):**
  - Guides `VideoRole.DANCE_SEQUENCE` stills (when `effective_shot_framing` resolves to `WIDE` or `MEDIUM`, respecting tight/close-up, silhouette, rear-view, and hands/detail overrides) to preserve comfortable headroom, visible feet, and open floor space.
  - Adds opt-in `video.auto_generate_end_frames` (default `false`) and sanitized `compose_end_frame_prompt(manifest, shot)` to synthesize `assets/stills/{shot_id}_end.png` right after the starting still passes on eligible non-lipsync first/last-frame and dance shots whenever a policy-allowed `flf2v` slot or declarative `first_last_frame` video profile is configured. Persists the passed starting still first, leases clients through `ProfileAwareComfyProvider` when no worker client is passed, refunds budget and cleans partial files on `ComfyCancelledError`, and falls back cleanly to single-still I2V on edit errors.
- **Character turnaround sheet cross-panel QC (`api.audit_reference_sheet`, `generation/reference.py`, `qc/vision.py`):** Audits generated 4-panel reference sheets for cross-panel headwear, accessory, and wardrobe contradictions before locking (with symlink, decodable-image, and layout allowlist validation), and strengthens `SHEET_NEGATIVE` and `SHOTS_SYSTEM` motion-variation guidance.
- **Stage 4 Frame-1 defect detection & automatic Stage 3 escalation (`retry.restart_still_on_frame1_defect`, default `true`):** Adds `VisionVerdict.frame1_defect` (propagated into video check metrics) and conservative per-clause Frame-1 fallback detection (`_find_frame1_defect_check`). When video attempt 1 fails Vision QC due to a defect already present in frame 1, `ShotRunner` automatically restarts Stage 3 with a targeted `director_note` (bounded by `retry.max_still_restarts`, never overriding `accepted_by_reviewer` stills or `CONTINUE` handoffs) instead of burning remaining video retries on a broken starting frame.
- **Contradictory prop auto-unbinding & singular hero-prop anti-duplication (`planning/prompts.py`, `generation/runner.py`, `qc/vision.py`):** Adds `is_prop_excluded_or_destroyed` to drop excluded or destroyed-to-remains props across planning, prompt composition, reference binding, and Vision QC; enforces single-instance wording when prop reference images are attached; and auto-unbinds conflicting/duplicated prop references in `ShotRunner._prop_paths` after 2+ failed still attempts citing prop conflict or duplication (while keeping prop refs for Vision QC).
- **Anti-studio-backdrop enforcement & structural retry classification (`planning/prompts.py`, `retry.py`, `qc/vision.py`):** Appends an environment-integration directive when character reference sheets are bound (skipping explicit studio/cyclorama sets and silhouette shots while preserving `PLATE_NOTE`), and classifies plain studio backdrop bleed as `defect_scope: structural` so retries trigger fresh generation rather than futile in-place repair.

### Fixed

- **Budget abort concurrency isolation (`generation/runner.py`):** Separates `_abort_event` (stop scheduling new dispatches) from `_inflight_cancel_event` (interrupt active `ComfyClient.run()` calls) so `BudgetExceeded` stops new work without canceling already-budgeted in-flight GPU renders, while caller cancellation and fatal errors still interrupt immediately.
- **Optional video workflow loading in `api.generate()` (`api.py`):** Loads configured `motion_transfer`, `flf2v`, and `dance` workflow slots on video runs, and loads `flf2v` on stills-only runs when `video.auto_generate_end_frames` is enabled.
- **Unified framing reconciliation across prompts, references, QC, and retries (`planning/prompts.py`, `planning/planner.py`, `generation/runner.py`, `qc/image.py`, `qc/vision.py`, `retry.py`):** Reconciles wide and distant-subject prose with `close_up`/`medium_close` shot metadata via shared `effective_shot_framing`, disabling face-panel routing on effective wide shots without breaking `slot_priority` graph alignment, deferring 0-face deterministic `face_present`/`face_framing`/`identity` checks to Vision QC on distant or intentionally obscured/head-down `ShotType.PERFORMANCE` shots (`is_face_obscured_prompt`) while keeping strict `LIPSYNC` face enforcement and foreground cutout checks, and hardening hands/detail cue detection against tight-framing compounds, botanical palms, profile/torso exclusions, and negated clauses.
- **Prompt budget action preservation (`planning/prompts.py`):** Demotes verbose bible/metadata tail clauses (`Style:`, `Palette:`, `Lighting:`, `Production notes:`, `Avoid camera/lighting choices:`) to optional fill in `fit_prompt_budget()` so tight `max_prompt_chars` budgets never truncate a shot's leading subject/action prose while keeping `World rule:` and continuity guardrails pinned.
- **Solo-vocal two-shot `LIPSYNC` guard & sustained fast-vocal threshold (`planning/planner.py`, `tuning.py`):** Routes multi-character `LIPSYNC` shots on solo-vocal tracks to mouth-locked `PERFORMANCE` shots (or clamps to the solo vocalist when no other `LIPSYNC` shot exists) to prevent co-star mouth bleed while preserving duet listener two-shots, and requires `>= 20%` sung share or `>= 12s` of rapid lines (or `>= 4.2 syl/s` overall) before flipping `rap_or_fast_vocal`.
- **Exterior plate lighting isolation, All-Sets derived plate deferral & prop lint hygiene (`planning/prompts.py`, `generation/plates.py`, `generation/preflight.py`):** Strips indoor-only practical lighting fixtures from global `visual_bible.lighting` on outdoor/exterior sets unless requested by that set's description; defers unlocked derived plates during All-Sets plate generation (normalizing blank/whitespace `set_name`); and filters cinematography terminology false positives from preflight prop coverage linting.
- **Uninhabited B-roll performer-note filtering (`planning/prompts.py`):** Filters performer, singer, dance-break, and group-formation `learned_rules` (`include_performer_notes=False`) on uninhabited `BROLL` shots while preserving lighting, grain, camera, and world rules.
- **Transient serverless/transport timeout retry tracking (`generation/runner.py`):** Classifies serverless `TIMED_OUT`/`TIME_OUT`, POSIX timeout/connection errnos (`ETIMEDOUT`, `ECONNRESET`, etc.), `RemoteProtocolError`, and HTTP `429`/`502`/`503`/`504` as transient errors so transport/queue timeouts reset same-error streaks cleanly instead of tripping deterministic same-error guards.
- **Vision QC token-cap widening & assembly intercut guards (`llm/base.py`, `llm/gemini_backend.py`, `qc/vision.py`, `assemble.py`):** Widens Vision QC response token ceilings to prevent truncated JSON verdicts (including on batch identity checks); tightens `intercut_plans` on slow non-hip-hop tracks (`< 80 BPM`) and skips A-B-A-B ping-pong intercutting of purely B-roll runs inside performer/narrative videos while preserving characterless visual manifests.

## [1.5.0] - 2026-12-08

Capability-based dance/FLF2V/motion-transfer routing, driving-video tempo retiming, cooperative cancellation & GPU/wall-clock run budgets, LLM prompt-cache & token-hint optimizations, QC/GPU throughput improvements, Layer 2 scene plans, and tempo/genre/vocal-density integration release — fully backwards compatible with `1.x`. Manifests from `1.0.0`–`1.4.0` load unchanged (`schema_version` `1`); `manifest.json` gains optional additive fields with safe defaults (`AssetState.upscaled_window` / `UpscaleWindow`, `SectionBeat.story_function`, `entry_state`, `blocking`, `beat_progression`, `exit_state`, and `Shot.driving_video_bpm`, `driving_video_beat_offset`, `driving_video_retime`), so builds older than `1.5.0` cannot read manifests carrying non-default values for those fields.

### Added

- **Capability-aware `motion_transfer`, `flf2v`, and `dance` workflow routing (`comfy/router.py`, `generation/runner.py`):** Routes per-shot `driving_video` to `motion_transfer`, non-lipsync `end_frame_path` (or non-singer `camera_path_zoom`) to `flf2v`, and non-lipsync `VideoRole.DANCE_SEQUENCE` to `dance` (after `draft_video`, guarding required inputs so prompt-only dance shots never route to workflows requiring `driving_video` or `end_image`), with missing-on-disk asset fallback and `lock_mouth` / `detect_face` forwarding. Validates `Shot.end_frame_path` against path traversal and control characters.
- **Driving-video tempo retiming & beat-boundary alignment (`generation/driving_retiming.py`, `video.driving_video_*`):** Automatically matches `driving_video` tempo and beat boundaries to the song BPM and shot beat grid (`video.driving_video_retime`, `driving_video_min_tempo_ratio`, `driving_video_max_tempo_ratio`, `driving_video_loop_mode`: `auto` | `forward` | `pingpong`, plus per-shot `driving_video_bpm`, `driving_video_beat_offset`, and `driving_video_retime` overrides).
- **Cooperative cancellation & GPU/wall-clock run budgets (`errors.py`, `api.py`, `mcp/tools.py`, `mcp/jobs.py`, `config.py`):**
  - Adds `ComfyCancelledError` and `ComfyTimeoutError` (subclasses of `ComfyError` / `ComfyJobError`) and threads `cancel_event` across generation, upscale, reference, plate, prop, and MCP background jobs so `mvd_task_stop` cancels cooperatively without burning attempt budgets.
  - Adds `retry.max_gpu_seconds_per_run` and `retry.max_wall_seconds_per_run` (plus `max_gpu_seconds` / `max_wall_seconds` kwargs on `mvdirector.api` generation and upscale functions) to bound GPU render time and wall-clock runtime per run.
- **LLM prompt-cache hints, reasoning-effort control & image-block caching (`llm/base.py`, `llm/*_backend.py`, `qc/vision.py`):** Adds provider-agnostic `cache_system`, `cacheable` content blocks, per-call `max_tokens`, and `reasoning_effort` request hints (`call_complete_json`), caches encoded JPEG image blocks across shots, batches multi-face identity checks (`FaceIdentityBatchVerdict`), and tracks `cache_creation_tokens` in telemetry.
- **Handle trimming before upscale & dynamic `scale_multiplier` (`upscale.trim_handles`, `upscale.trim_margin_frames`, `UpscaleWindow`):** Optionally trims unused head/tail handle frames (retaining `trim_margin_frames`, default `3`, to absorb temporal edge artifacts) before upscaling, records `AssetState.upscaled_window` so assembly conforms accurately, and binds dynamic `scale_multiplier` for resolution-scaling upscalers.
- **Layer 2 scene plans, narrative staging & tempo/genre/vocal-density integration (`models.py`, `audio/genre.py`, `audio/foley.py`, `planning/`, `qc/`, `assemble.py`, `tuning.py`):**
  - Extends `SectionBeat` with `story_function`, `entry_state`, `blocking`, `beat_progression`, and `exit_state` so consecutive shots advance chronologically instead of repeating static moments.
  - Integrates resolved song genre (`audio/genre.py`), tempo, and vocal density across `mvd analyze --tune`, `mvd tune`, `segmenter.py`, `scored_cutter.py`, `planner.py`, `qc/`, and `assemble.py` (including optional `beat_motion_bonus` tie-breaking in `AssetState.best_attempt()`).

### Changed

- **Performance-first defaults (`config.py`):** Enabled `comfy.sort_batch_for_cache: true` and `qc.skip_vision_on_hard_fail: true` by default to keep ComfyUI text-encoder/reference caches warm and skip Vision QC calls whenever a fast deterministic check has already hard-failed.
- **Solo-vocal `planning.vocals: auto` routing & harmony diarization (`planning/planner.py`, `audio/analysis.py`):** `planning.vocals: auto` now locks single-vocalist tracks (including tracks with layered backing harmonies) to the primary vocalist while still routing genuine duets/ensembles across singers, and deduplicates overlapping character names with Unicode NFD/punctuation-aware single-pass prompt replacement.
- **Local test harness CPU guardrails (`tests/conftest.py`):** Caps local xdist workers (`<= 4`) and BLAS/OpenMP/Numba/OpenCV/Torch threads while sharing `sample_mp4` fixtures.

### Fixed

- **Single-endpoint chunked upscale ordering (`generation/upscale.py`):** Tracks `distinct_clients` on `_ClientPool` so single-server ComfyUI pools submit shot chunks in deterministic chronological order while preserving full concurrent chunk parallelism (`min(n_chunks, pool.distinct_clients)`) across multi-GPU endpoint pools.
- **QA audit hardening across LLM, QC, upscale, store, and MCP (`#114`).**

## [1.4.0] - 2026-12-06

Cinema timebase, multilingual & music-style generalization, realism prompting, optional I2V pre-roll, and Vision QC / retry calibration release — fully backwards compatible with `1.x`. Manifests from `1.0.0`–`1.3.1` load unchanged (`schema_version` `1`); `manifest.json` gains optional additive fields with safe defaults (`Manifest.fps_rational`, `AssetState.strategy_reset_through`, `Attempt.preroll_seconds`), so builds older than `1.4.0` cannot read manifests carrying non-default values for those fields.

### Added

- **Rational cinema/broadcast timebase lock (`video.fps_rational`, `mvdirector.timebase`):** Supports exact rational frame rates such as `24000/1001` (`23.976`), `30000/1001` (`29.97`), and `60000/1001` (`59.94`) across config validation, manifest metadata (`Manifest.fps_rational`), planners, and FFmpeg assembly (`null` preserves exact integer `video.fps`).
- **Non-destructive live-action color matching (`video.live_action_color_match`, `qc/color_drift.py`):** Enabled by default (`true`); measures exposure, white balance, black floor, and sensor grain from adjacent live-action clips and matches AI cutaway clips to them during assembly while leaving live-action clips untouched.
- **Optional leading I2V pre-roll trim (`video.i2v_preroll_seconds`, default `0.0`):** Renders extra leading seconds (`0.0..2.0`) on eligible non-lipsync, non-audio, non-handoff, non-montage I2V shots to bypass start-frame motion stiffness, clamped safely to profile `max_duration_sec` and quantized frame-grid headroom. Pre-roll frames are recorded on `Attempt.preroll_seconds`, skipped during `VideoQC` and `clip_selector` centering, and trimmed cleanly in both standard (`assemble.py`) and long-form mix (`mix_assemble.py`) assembly.
- **Empirically validated realism prompting & viewer-side character sheets (`planning/prompts.py`, `planning/planner.py`):**
  - Guides shot planning to budget ~1 clear physical action beat per 2 seconds (unhurried micro-acting rather than stacked sequential actions).
  - Replaces passive silent-listener cues in multi-character lip-sync shots with active silent reaction cues (eye tracking, subtle head tilt, natural blinking, breathing/posture shifts, mouth gently closed).
  - Adds `scrub_freeze_words()` to convert mannequin triggers (`standing frozen in place`, `completely motionless`, `without moving a muscle`, `goes limp`, `body locked rigid`) into living-stillness cues while preserving weather/environment nouns and static camera locks.
  - Adds `rewrite_sheet_asymmetry_for_viewer()` to translate unilateral anatomical left/right traits into pure viewer-side per-panel placement with Front↔Back mirror swaps and `Always:` deduplication.
  - Extracts explicit non-standard scale and world-physics rules from `visual_bible.rules` into per-shot `World rule:` tail clauses protected through `fit_prompt_budget()`.
  - Adds `is_static_camera_motion_prompt()` to append an explicit focal-length and framing lock on single-take static-camera shots.
- **Arbitrary N-language detection, stratified multilingual hints & fuzzy alignment (`tuning.py`, `audio/lyrics.py`, `planning/scored_cutter.py`):**
  - Dynamic Unicode script-family detection (`_distinct_script_families`), Han-only Chinese passage detection alongside Japanese kana, expanded Latin Extended-A/B word matching with 6 additional Latin stopword lexicons (`nl`, `pl`, `tr`, `tl`, `ro`, `sw`), abjad syllable estimation for Arabic and Hebrew, and automatic clearing of conflicting `prepare.whisper_language` locks when `whisper_multilingual=True`.
  - Stratified `build_stratified_vocab_hint()` fits every script and timeline section inside Whisper's 800-character `initial_prompt` budget with per-script snippet caps.
  - Fast trigram/token pre-filtered monotonic fuzzy fallback alignment and unmatched diacritic edge expansion in `align_lines_to_words()`, plus Unicode-aware anchor matching and multilingual section headers in `scored_cutter.py`.
- **Beatless cutting, DSP vocal regimes & extended instrumental spans (`audio/cut_features.py`, `audio/stem_autopsy.py`, `planning/planner.py`):**
  - `beat_pulse()` returns `0.0` (off-grid) when real onsets do not align with the beat grid anywhere, activating off-grid phrase-following on beatless/ambient/classical/rubato tracks.
  - Loudness gating prevents harsh/metal screams from being misclassified as intimate macro cues, and 150 ms tonal-voicing flanks prevent consonant-heavy rap plosives from flooding `editorial_lock=True`.
  - Extended non-vocal instrumental stretches (`>= 15s`) allow cutaways beyond `_MAX_CUTAWAY_RUN`.
- **Bounded interactive redo budget & clean redo ladder reset (`retry.interactive_redo_attempts`, `AssetState.strategy_reset_through`):**
  - `retry.interactive_redo_attempts` (default `2`) and optional `attempts` parameter on `api.reject()` cap extra attempts granted per user-initiated redo.
  - `AssetState.reset()` clears stale `param_overrides` and advances `strategy_reset_through` so reviewer-initiated redos restart the retry ladder and plateau detector cleanly while keeping prior attempts eligible as fallback unless superseded.
  - Added `RetryPolicy.is_plateaued()` and `ShotRunner._should_bail_out_plateau()` to stop burning bonus retries when configured strategies are exhausted and consecutive attempts stall on the same hard check(s) with `< 0.03` score gain.

### Changed

- **Native draft resolution preservation (`assemble.py`):** `mvd assemble --draft` now preserves native draft clip resolution rather than scaling draft takes up to full output dimensions.
- **Provider-agnostic prompt-cache prefix ordering (`planning/planner.py`, `qc/vision.py`):** Places static project context (`VISUAL BIBLE`, characters, sets, props, production rules) ahead of per-batch section arcs in shot planning, and hoists `PROJECT BIBLE & RULES` ahead of per-shot references/frames in both single-pass and Blind Pass 2 `VisionJudge` prompts for byte-identical cross-shot prefixes.
- **Observe-first Vision QC & severity calibration (`qc/vision.py`, `qc/image.py`, `retry.py`):**
  - Added observe-first `observed_summary` and `defect_scope` (`localized` vs `structural`, propagated as `structural_defect=1.0`) to `VisionVerdict`, routing structural defects to full regeneration while allowing `repair_still` for localized defects and moderate `vision_character` drift (`score >= 0.25`) and skipping no-op score-only repairs.
  - Expanded Vision QC to catch unintended mid-clip zoom-in/scale drift (`>~25%` tighter on static cameras), spontaneous unrequested emissive/neon surface glow, static prop fusion, singular prop duplication, wrong/malformed focal prop geometry, implausible prop scale, and extra b-roll figures — while exempting Frame-1 inherited static traits in video QC, requested synchronized dance choreography/backup dancers, and intentional strobe/stage lighting.
  - Calibrated stylized/non-human QC: preserves distinctive facial accessories on wide shots, avoids human `"~7.5 heads tall"` cues on stylized proportions, caches locked-reference face-detector probes to defer unrecognizable stylized faces to Vision QC, skips frontal face checks on overhead wide shots, and softens marginal `10.5%–14%` `WIDE` `face_framing` when vision-confirmed.
- **Dependencies (`constraints.txt`):** Bumped `filelock` to `4.3.0` for `pip-audit` compliance.

### Fixed

- **Framing, rear-view, silhouette & macro prop prompt hygiene (`planning/prompts.py`, `planning/planner.py`, `generation/runner.py`, `generation/preflight.py`):**
  - Tightened rear-view, silhouette, overhead-camera, and explicit-wide regexes to prevent false matches on background details (`city view behind her`), facial expressions (`wide smile`), or wide-angle close-ups; added hyphenated fraction stopwords (`one-third`, `two-third`, `third`, etc.) in preflight coverage linting.
  - Routed explicit three-quarter performance shots to the `three_quarter` reference panel, skipped tight `y=0` face panels on stylized headroom close-ups, decoupled extra studio turnaround panels on silhouettes and `WIDE` shots with locked set plates, and prevented full-object exterior dimensions from overriding extreme macro B-roll close-ups of large (`>= 100 cm`) props.
  - Removed remaining track-specific phrasing across planner, prompts, retry, runner, QC, and bench config so heuristics stay song- and genre-agnostic.
- **Vision QC high-cutoff calibration & wardrobe helper (`qc/vision.py`, `generation/reference.py`):** Tracked active hard cutoffs dynamically in `format_scoring_calibration` (with upward rounding so 2-decimal passing bands never fall below high unrounded cutoffs), and fixed `missing_used_wardrobe_states(shot_ids=[])` to scope to zero shots rather than all shots.
- **Profile CLI security hardening (`comfy/profiles.py`, `comfy/router.py`):** Enforced safe filename-derived profile IDs in `mvd profiles --dir`, rejected control/bidi/separator characters and oversized names in `LicenseSpec.name`, and escaped Unicode format/bidi characters in warning logs.

## [1.3.1] - 2026-12-05

Patch release hardening `list_bundled_profiles()` and `mvd profiles --dir` against symlinks and corrupt bindings files.

### Fixed

- **Resilient, symlink-safe profile listing (`list_bundled_profiles`, `mvd profiles --dir`):** Refuses to follow symlinked `*.bindings.json` entries via `os.lstat` (`S_ISLNK`/`S_ISREG`) and `os.open(..., O_NOFOLLOW | O_NONBLOCK)` with bounded `1 MiB` reads, and warns-and-skips unreadable, oversized, non-UTF-8, malformed JSON, schema-invalid, or empty-stem bindings files instead of stopping at the first bad file. Warning log reasons are sanitized to single lines with control characters escaped.

## [1.3.0] - 2026-12-04

Capability-based multi-model routing and model-agnostic core release, fully backwards compatible with `1.x`. The pipeline's core logic no longer names, detects, or special-cases any image or video model: all model behavior comes declaratively from workflow bindings `profile` metadata and `project.yaml`. Every model-specific behavior from `1.2.0` continues to work unchanged through a deprecated compatibility layer (`mvdirector.compat.legacy`) that logs a warning naming the model-agnostic replacement; that layer and the legacy templates are removed in `2.0`. Manifests from `1.0.0`, `1.1.0`, and `1.2.0` load unchanged (`schema_version` `1`), and unset/default profile provenance fields are omitted on save for forward compatibility.

### Added

- **Declarative workflow profiles & capability-based multi-model routing (`profiles`, `routing`, `policy`):** Workflow bindings accept an optional `profile` metadata block (`capabilities`, `temporal` with named frame-count quantizers `exact`, `4n+1`, `8n+1`, `17k+5`, `fixed`, `linear`, `resolution`, `prompt_dialect`, `resources`, `license`). `ProfileRouter` selects per-shot image and video profiles via per-shot overrides, ordered `routing.rules`, deterministic semantic role inference (`ImageRole`, `VideoRole` including `DANCE_SEQUENCE`), the Lip-Sync Skip Rule, and commercial/territory/VRAM/cost policy gating, falling back cleanly to legacy workflow slots.
- **Profile-grouped scheduling, worker affinity & cross-profile retry escalation:** `ShotRunner` batches shots by profile (`_sort_for_cache`), runs clean memory transitions on profile switches, tracks per-shot and per-attempt provenance (`image_profile`, `video_profile`, `Attempt.profile_id`, `render_seconds`, `actual_fps`, `actual_duration_sec`, `has_audio`), grounds shots against approved anchors (`enforce_approved_anchors`, `anchor_asset_ids`), and escalates failing shots across profiles via `RetryStrategy.ESCALATE_PROFILE` (`retry.profile_escalations`). The additive `ProfileAwareComfyProvider` protocol (`lease_for_profile`) enables profile- and VRAM-aware worker leasing with automatic fallback to `lease()`.
- **Mixed-FPS assembly & post-pass normalization:** Assembly unconditionally probes mixed-FPS takes (`actual_fps` → `media.probe`) and supports opt-in `video.step_down_fps`, `video.paper_grain_strength`, and validated `post_recolor_mask` + `post_recolor_hex` FFmpeg `maskedmerge` recoloring.
- **Per-profile QC telemetry & calibration:** `mvd qc-report --by-profile` and `mvd calibrate --by-profile` report pass rates and threshold suggestions broken down by workflow profile, with non-breaking `"by_profile"` JSON output.
- **`mvd profiles` CLI, `api.list_bundled_profiles()` & profile-driven audio slicing:** Inspect and policy-check bundled workflow profiles or any bindings folder (`--dir`, `--commercial-only`, `--territory`, `--modality`, `--max-vram`, `--json`). Added 10 additional bundled profile templates and profile-driven `audio_source` (`mix` vs `vocals`) audio slicing for dance/performance workflows.
- **Free-text prompt cues & neutral starter bindings:** `comfy.still_prompt_cue` / `comfy.motion_prompt_cue` and per-workflow `prompt_dialect.still_cue` / `motion_cue` append custom wording to composed still and motion prompts (workflow cues override project cues). `mvd init` scaffolds model-neutral `t2i`, `still`, `lipsync`, and `i2v` starter bindings whose grids come from `project.yaml`. `mvd setup --video-preset` accepts `8n+1`, `4n+1`, `exact`, and `custom`. A model-agnostic guard test fails if a generation-model name appears in core code outside the deprecated compat layer.
- **Ensemble simultaneous member caps, wide still sizing & 0-based autogrow compaction:** Enforces a default of 5 and hard ceiling of 7 simultaneous members per frame, auto-promotes 6–7 person non-lipsync shots to wide framing at a minimum `1536x864` still resolution (`resolve_still_size()`), and extends autogrow image slot compaction to 0-based `images.image0`..`images.imageN` bindings.
- **Expanded Vision QC rubric:** Flags incomplete/gutted vehicles, impossible physical containment (e.g., floating seats outside a cabin), and mirror-reflection pose/identity mismatches.

### Deprecated (removed in 2.0)

- `comfy.prompt_profile` and `prompt_dialect.prompt_profile`: still accepted and translated into the identical cue text; reading `.prompt_profile` and the composers' `prompt_profile=` keyword still work. Set the explicit cue fields instead.
- Capability guesses from workflow file names (64px grid, NAG support, latent sizing): still applied below explicit metadata, with a warning when they change the result. Declare `resolution.size_multiple`, `capabilities.supports_nag`, and `capabilities.requires_latent_size` in the bindings `profile` block instead.
- The model-named `mvd setup --video-preset` keys and quantizer aliases: still accepted with the same settings. New projects keep the 1.2 default preset until 2.0.
- The model-specific bindings in `templates/workflows/` and the model-named default `comfy.workflows` entries: still shipped byte-identical and scaffolded by `mvd init`. 2.0 switches the defaults to the neutral starters; model-specific examples are maintained downstream.

### Changed

- **Model-agnostic docs & templates:** Docs, the MCP bootstrap guide, and the ComfyUI Dockerfile no longer recommend specific image or video models.
- **Faster CI & test harness:** Cached dependency installs and Numba JIT artifacts, sharded `pytest` runs across workers, pinned third-party Actions by commit SHA, and documented local test sharding and ML opt-outs in `CONTRIBUTING.md`.

### Fixed

- **1.x compatibility & CLI hardening:** Legacy `mvd setup` presets continue writing `comfy.prompt_profile` verbatim for 1.2 rollback compatibility; `mvd profiles --dir` skips non-regular files/FIFOs, caps bindings files at 1 MiB, and escapes log values in deprecation warnings.
- **Test determinism & code quality:** Eliminated an xdist wall-clock timing flake in the splice-click dedup complexity test, made the pooled-provider concurrency peak test deterministic, and resolved GitHub Code Quality findings in `runner.py`, `models.py`, `calibrate.py`, and `comfy/client.py`.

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
