# Pipeline, Assets, Quality Checks & Review

## Project Layout

```text
my-song/
  project.yaml          configuration
  inputs/               mix, stems, lyrics, style brief
  workflows/            your ComfyUI workflows and their bindings
  analysis.json         written by `mvd analyze`
  manifest.json         the shot list and full generation history
  assets/
    reference/          sheet candidates, locked <state>_sheet.png, panel crops, and turnaround videos
    plates/             set plate candidates and locked <set>.png
    props/              hero prop candidates and locked <prop>.png
    previz/             3D camera-blocking plans (*.plan.json) and rendered MP4s
    segments/           cached per-chapter rendered MP4s and JSON stamps (when `mode: mix`)
    audio_slices/       per-shot vocal slices (and black-screen audio_video MP4s)
    stills/             s001_a01.png ... (shot id, attempt number)
    videos/             s001_a01.mp4 ... (and upscaled clips from `mvd upscale`)
  output/               final and draft videos
```

Every attempt is kept on disk and recorded in the manifest with its seed, prompt, parameters and QC report, so any result can be reproduced or audited. All paths resolved through `Project` and workflow bindings enforce strict containment inside the project root, and shot, wardrobe, and reference identifiers are validated against `SAFE_ID`. JSON Schemas for both state files are in `schemas/`, with filled-in examples in `examples/`.

---

## Audio-Only Preparation (`mvd prepare`)

If you only have a single `.mp3` or `.wav` file (no stem split, no lyrics file, and no style brief), install the `stems` and `align` extras (`pip install -e ".[stems,align]"`) and run:

```bash
mvd prepare /path/to/song.mp3
```

`mvd prepare` transcodes the track to `inputs/mix.wav`, separates `inputs/vocals.wav` (and `inputs/drums.wav` if `inputs.drums` is configured) with Demucs so lip-sync and vocal detection work, transcribes the isolated vocals with `faster-whisper` (default `large-v3-turbo`), and uses the configured LLM (or a deterministic fallback when `llm.enabled: false`) to structure `[Section]`-tagged `inputs/lyrics.txt` and infer a lip-sync-ready `inputs/style.md` from the lyrics and audio dynamics. With `auto_tune: true` (the default), `mvd prepare`, `mvd analyze`, and `mvd plan` automatically detect non-English or code-switching languages, vocal mode (`solo`, `duet`, `group`, `instrumental`), rap/fast-flow density, drops/vocal chops, extreme vocals, and non-4/4 meter cues (`analysis.json` stores `track_profile`), adjusting default `prepare.whisper_*`, `video.*`, and `planning.max_lipsync_share` parameters accordingly (run `mvd tune` to preview or `mvd tune --apply` / `mvd analyze --tune` to persist them into `project.yaml`). Pass `--overwrite` to re-separate stems or replace non-starter `lyrics.txt` / `style.md`. Set `inputs.word_timestamps` (for example `inputs/word_timestamps.json`) before running `mvd prepare` to also save the word timings; `mvd analyze` then reuses them instead of transcribing the vocals a second time. Review the inferred `lyrics.txt` and `style.md` before `mvd plan`: they come from automatic transcription and a model's reading of the lyrics.

### Language Support & Known Limitations

Stem separation, beat/energy analysis, audio-driven lip-sync generation, and lip-sync/vision QC are language-agnostic, and visual bibles/prompts are always written in English. Vocal transcription uses `faster-whisper` (`large-v3-turbo` by default, covering Whisper's 99 supported languages), with the following caveats:

- **Singing transcription accuracy:** Singing is harder for Whisper than speech. Long instrumental intros, heavy vocal effects, or low-resource languages can cause mis-detected languages or garbled lines—especially in audio-only `mvd prepare` runs. Always review `inputs/lyrics.txt` before `mvd plan`, or supply your own `inputs/lyrics.txt` and set `prepare.whisper_language` explicitly in `project.yaml`.
- **N-language & multi-script support in `auto_tune`:** Automatic script/language detection uses dynamic Unicode script-family detection across arbitrary script combinations (distinguishing Han-only Chinese passages alongside Japanese kana), expanded Latin Extended-A/B matching with stopword lexicons across common European and global Latin-script languages (including `en`, `es`, `fr`, `pt`, `it`, `de`, `vi`, `id`, `ms`, `nl`, `pl`, `tr`, `tl`, `ro`, `sw`), plus **Chinese, Korean, Japanese, Hindi (Devanagari), Cyrillic-script Russian, Ukrainian, Belarusian, Serbian, Macedonian, Kazakh, Uzbek, Tajik, Tatar, Bashkir, and Mongolian (Cyrillic languages without distinctive letters, such as Bulgarian, are read as Russian), Arabic, Thai, Greek, Hebrew, Bengali, Punjabi (Gurmukhi), Gujarati, Tamil, Telugu, Kannada, Malayalam, Georgian, Armenian, Amharic, Khmer, Burmese/Myanmar, and Lao**. When `prepare.whisper_multilingual: true` is active (or detected from multi-script/multilingual lyrics), conflicting `prepare.whisper_language` locks are cleared automatically, `build_stratified_vocab_hint()` fits every script and timeline section inside Whisper's 800-character `initial_prompt` budget, and `align_lines_to_words()` uses a fast trigram/token pre-filtered monotonic fuzzy fallback for singing transcriptions with diacritic or orthography drift. Other Latin-script languages without stopword tables fall back to Whisper `large-v3-turbo`'s automatic language detection; set `prepare.whisper_language` manually in `project.yaml` when you want a strict single-language lock.
- **Audio-only code-switching:** When starting from a single `.mp3`/`.wav` with a generic filename, `mvd prepare` defaults to single-language detection (`prepare.whisper_multilingual: false`). For bilingual or multilingual audio-only tracks, set `prepare.whisper_multilingual: true` in `project.yaml` before running `mvd prepare`.
- **Syllable-rate / rap auto-detection:** Measured syllable rates (`rap_or_fast_vocal`) work across Latin, Cyrillic, Greek, CJK, Kana, Hangul, Thai/Khmer/Lao/Tibetan/Myanmar, Brahmic/Indic scripts (Hindi/Devanagari, Bengali, Punjabi, Gujarati, Tamil, Telugu, Kannada, Malayalam), and abjad scripts (unvocalized Arabic and Hebrew are estimated from consonant length). If a language's pacing still triggers too many or too few rapid-delivery cuts, set `video.cut_mode: phrases` (or `scored`) and `planning.max_lipsync_share` explicitly in `project.yaml`.

---

## Pre-Production Brief (`mvd brief`)

If you do not already have lyrics and a Suno style prompt, `mvd brief` uses the configured LLM to draft `inputs/lyrics.txt` (with `[Section]` tags) and `inputs/style.md` from a short concept:

```bash
mvd brief --idea "rain-soaked cyberpunk rooftop duet" --duration 180 --vibe "synthwave, melancholic"
```

Pass `--overwrite` to regenerate existing `inputs/lyrics.txt` and `inputs/style.md`.

---

## How the Model Directs the Video

`mvd plan` makes two kinds of call to the configured LLM, both returning JSON that is validated before use.

### 1. The Visual Bible (one call)

Given your style brief, lyrics, song sections in order, and acoustic `Analysis.musical_features` (key/mode, spectral brightness, harmonic vs. percussive texture, dynamic range, and onset density — plus a compact MP3 of `inputs/mix.wav` automatically attached when using an audio-capable backend like Gemini), the LLM returns:

| Field | What it is | Where it is used |
|---|---|---|
| `interpretation` | Director's reading of the song (`SongInterpretation`: `meaning`, `tone`, `music_feel`, recurring `visual_motifs`, and Layer 2 per-section `section_beats` with `emotion`, `story_function`, `entry_state`, `visual_beat`, `blocking`, `beat_progression`, `exit_state`, and `camera_energy`) | Threads thematic motifs, spatial blocking, and chronological beat progression into every shot-direction batch so consecutive shots advance instead of repeating static moments |
| `concept` | The idea tying the video together | Shown to the LLM on every shot call |
| `characters` | Permanent cast appearance (`appearance`, optional `age`, `invariants`, `parent_character`, `wardrobe`, `references`); solo projects use one entry (`Manifest.character` aliases the primary entry) | Added to every singer still prompt; checked by the vision judge. `age` (else age cues in `appearance`) picks age-appropriate skin-realism wording for reference sheets and shot prompts |
| `wardrobe` | Costume states per character in order of appearance, each with an id (`cape`, `bare`) and a full description of fabric, drape and what is absent | Tracked per character (`wardrobe` + `character_wardrobes`) |
| `style`, `palette`, `lighting`, `negative_prompt` | Look of the video (consistent film stock and grade across sets) | Added to still prompts; the negative prompt goes to every generation |
| `settings` | Sets (`SetDesign`), each with a name, song sections, description (naming a mid-depth focal object), optional `parent_set`, and movement notes | Description added to each shot's still prompt; movement notes guide the LLM |
| `props` | Optional hero objects (`PropDesign`) reused across shots | Locked as `assets/props/<prop>.png` and forwarded to `still` + `VisionJudge` |
| `rules` | Short rules every shot follows (camera language, physical camera placement, continuity, effects) | Shown to the LLM on every shot call and to the vision judge |

### 2. Shot Direction (batched calls)

For each shot the LLM receives its song section (and matching `SectionBeat` from `interpretation`), time, position in the song, type, duration, intensity, pace label (`calm`, `moderate` or `high`, plus the shift from the previous shot across batch boundaries), and lyrics, along with the concept, `visual_motifs`, rules, wardrobe states, sets, and the last four shots already directed so batches stay consistent. It returns the framing, set, wardrobe state, `still_prompt`, and `motion_prompt`.

The shot-direction prompt also steers the creative arc: a section arc (restrained first verse, escalation at the first chorus, a second verse that is not a repeat of the first, a bridge that breaks the pattern, a final-chorus payoff), the four pace levers (cut speed, movement in the frame, shot scale, and camera movement), off-lens looks in verses with direct eye contact on the pre-chorus build and chorus hook, at least three looks, real-time physical action budgeting (~1 clear physical beat per 2 seconds, spending detail on micro-acting rather than stacked sequential actions), a visible change every 2 to 4 seconds without a camera move on singing shots, and a striking frame every 30 seconds. Static project context (Visual Bible, characters, sets, props, and production rules) is placed ahead of per-batch section arcs so consecutive batches share a byte-identical prefix for prompt-cache reuse. These steer the model rather than being hard-enforced.

### Deterministic Rules Enforced in Code

- **Cut points, voice diarization, and solo vs simultaneous duet staging come from the audio.** Shots cover the song with no gaps and land on bar lines (or vocal phrases when `video.cut_mode: phrases`). Default `video.min_clip_seconds` is `2.5` (legacy configs setting `max_clip_seconds < 2.5` without an explicit `min_clip_seconds` auto-clamp cleanly), and optional `video.broll_min_clip_seconds` lets high-intensity instrumental B-roll cut faster while sung lip-sync shots stay readable at `>= min_clip_seconds`. `mvd analyze` refines `vocal_windows` with Whisper speech clusters (even without `lyrics.txt` in `lipsync` mode) to drop Demucs instrumental bleed, and diarizes multi-singer vocal stems into solo voice clusters (`voice_1`, `voice_2`) and simultaneous harmony/unison turns (`both`) in `Analysis.vocal_turns`, splitting even zero-gap transitions (`solo <-> solo` and `solo <-> both`). When lyric tags name multiple vocalists (`[Verse 1: Elias]`, `[Chorus (Odalie)]`, `[Chorus: Both]`, `[Chorus: Elias & Odalie]`) or `vocal_turns` detects multiple voices, cuts land on vocal transitions rather than snapping across active singing, `Shot.singers` records who is actively singing (widening simultaneous duet shots to `medium_close` two-shots, instructing silent listeners in solo two-shots to keep mouths closed, and requiring two present/synced faces in `ImageQC` and `VideoQC`), and `AudioSlice.mute_spans` silences foreign vocals across handles/solo turns plus non-singing lead-in, tail, and internal instrumental gaps so stem bleed never drives false mouth movement. Setting `video.dynamic_pacing: true` also scales shot length inversely with bar loudness and snaps structural sections to bar lines.
- **180-degree line of action and eyelines:** Shots carry optional `camera_side` (`left`/`center`/`right`), `look_direction` (`screen_left`/`screen_right`/`camera`) and `ots_shoulder` (`left`/`right`). After planning, adjacent non-wide shots in the same set are repaired deterministically: multi-character cuts keep the previous `camera_side` instead of flipping left/right, alternating solo reverse shots of different characters get complementary eyelines (`screen_left` answers `screen_right`), and consecutive over-the-shoulder shots of the same cast keep the same shoulder. The repaired eyeline and shoulder are written into the still prompt (unless the planner's prose already states them) and given to the previz planner.
- **Empty-scene `performance` guard:** If the LLM writes an empty landscape/object `still_prompt` on an instrumental `performance` shot without setting `type: broll`, `mvd plan` automatically converts it to `broll` (when within the 2-cutaway run limit) so the singer portrait is not pasted onto an empty establishing shot.
- **Lip-sync framing:** A shot starts as `lipsync` when enough of it is sung (`video.lipsync_min_vocal_fraction`), before `planning.max_lipsync_share` thins excess sung shots into cutaways. Lip-sync shots get the vocal-stem slice and are never framed wider than `planning.lipsync_widest_framing` (`medium_close` by default).
- **Solo tracks with a story cast:** `planning.vocals: auto` (the default) locks single-vocalist tracks (including tracks with layered backing harmonies) to the primary vocalist while routing genuine duets and ensembles across singers, and routes multi-character `LIPSYNC` shots on solo-vocal tracks to mouth-locked `PERFORMANCE` shots (or clamps to the solo vocalist when no other `LIPSYNC` shot exists) so co-stars never experience mouth bleed. `planning.vocals: solo` always locks sung shots to the primary character; `planning.vocals: multi` always enables multi-singer routing. Measured fast-vocal detection (`rap_or_fast_vocal`) requires sustained rapid delivery (`>= 20%` sung share or `>= 12s` of rapid lines, or `>= 4.2 syl/s` overall) alongside genre/tempo profiling (`audio/genre.py`).
- **Close-up face detail on single-reference workflows:** with `reference.closeup_face_panel: true`, `close_up` stills bind the locked sheet's cropped face panel as `reference_image` instead of the full-body front panel, which keeps close-ups tight and faces sharper at the cost of outfit detail. It applies only when the still workflow has no separate `reference_face` input and the face panel exists on disk.
- **How much of the song is the singer singing to camera:** `planning.max_lipsync_share` caps it, by screen time. A rough guide from music-video practice: `0.7` for a performance-driven video, `0.45` for a hybrid (the usual commercial mix) and `0.2` for a narrative one. Sung shots over the cap become cutaways: no singer, the vocal plays over an object, place or detail that fits the lyric. The quietest non-chorus/non-hook shots go first (including verses, pre-chorus, bridge or outro); chorus and hook shots and the last sung shot always stay, in a duet each singer keeps at least half of their sung shots on camera, and the singer is never off screen for more than two shots in a row (including when the LLM turns instrumental `performance` shots into `broll`, except during extended `>= 15s` non-vocal instrumental stretches/drops). Cutaways need no face to stay consistent and no lip-sync, so they also cut render time. The default is `0.45`, the hybrid mix; set `null` to keep every sung shot on camera, or `0.7` for a performance-driven video. `mvd plan` logs the resulting share and the number of distinct sets, and warns when an LLM plan has fewer than three sets (on plans with at least three shots).
- **Pace checks and rule-based framing:** Without an LLM, performance shots and cutaways are framed wide, medium or medium-close by pace, with matching movement notes, and singing shots tighten from `medium_close` to `close_up` as pace rises while keeping a steady camera. `mvd plan` warns when every shot has the same framing or when shot scale runs strongly against the song's intensity (`r < -0.25`).
- **Set fallback:** A set name not in the bible is matched loosely, else replaced with the first set.
- **Monotonic wardrobe (`planning.wardrobe_monotonic`):** Wardrobe moves forward through each character's list by default; set to `false` if costumes change back and forth. A shot's wardrobe state is what is worn in its **first frame**.
- **Motion, dance & realism prompt guards:** `video.motion_single_take` (keep shots as one continuous camera move unless `planning.allow_multicut_shots` / `Shot.allow_cuts` opts into multi-cut montage), `video.motion_no_subtitles`, `video.motion_no_music`, and `video.motion_include_lyrics` append deterministic video-generation constraints to `motion_prompt`. `compose_still_prompt` and `compose_motion_prompt` share unified `effective_shot_framing` reconciliation (preventing wide/distant prose from fighting `close_up`/`medium_close` metadata), append full-body dance framing guidance on `WIDE`/`MEDIUM` `VideoRole.DANCE_SEQUENCE` shots (headroom + visible feet + open floor space, respecting tight/silhouette/rear-view/detail overrides), append an environment-integration directive when character reference sheets are bound (skipping explicit studio/cyclorama sets and silhouettes so plain studio backdrops do not bleed into locations), filter performer/dance/crowd `learned_rules` on uninhabited `BROLL` shots, and demote verbose bible tail clauses in `fit_prompt_budget()` so tight `max_prompt_chars` budgets never truncate leading subject/action prose while preserving pinned `World rule:` clauses. `compose_motion_prompt` also replaces passive silent-listener text in multi-character lip-sync shots with natural silent reaction cues (eye tracking, subtle head tilt, blinking, breathing, mouth gently closed), scrubs literal mannequin freeze-words (`standing frozen in place`, `completely motionless`, `goes limp`) into living-stillness cues while preserving weather nouns and camera locks, and appends an explicit focal-length/framing lock on single-take static-camera shots. In `mode: mix`, the `No subtitles, no text.` guard is left out: mix loops are uninhabited and never carry lyrics, and naming text in a positive prompt primes some distilled (`cfg: 1`) video models to fade in fake opening credits or title cards.
- **Clips, handles, pre-roll, rational timebases & finishing:** Clips use handles (`video.handle_seconds` on each side) and optional leading I2V pre-roll (`video.i2v_preroll_seconds`, default `0.0`, range `0.0..2.0` on non-lipsync, non-audio, non-handoff, non-montage I2V shots, clamped safely to profile `max_duration_sec` and frame-grid headroom, skipped during `VideoQC` and `clip_selector` centering, and trimmed at assembly in both standard and mix modes) and are trimmed to frame-exact length at `mvd assemble` on either integer `video.fps` or an exact rational cinema/broadcast timebase (`video.fps_rational`, e.g. `24000/1001` / `23.976`, `30000/1001`, `60000/1001`), with the original mix replacing all generated audio (or a smoothly ducked mix when shots specify `sfx_path`). `video.sync_delay_compensation` (opt-in; the default MediaPipe lag estimate is noisy on sung vocals) shifts clip in-points within handles to compensate measured lip-sync lag; `video.audio_vae_offset_seconds` and `video.audio_mirror_pad` (aligned to the effective video frame grid) tune slice alignment for joint AV models; `video.assembly_intercut` (with `assembly_intercut_min_intensity` and `assembly_intercut_anticipation_frames`) beat-locks contiguous high-intensity non-lipsync video runs at assembly time with exact frame conservation and zero extra GPU renders while keeping lip-sync shots, calm holds, and `continue` chains intact; `video.multi_take_coverage` (opt-in, with `multi_take_max_seconds`, `multi_take_burst_threshold_seconds` default `1.8`, and `multi_take_solo_floor_seconds` default `2.2`, which must be at least the burst threshold) consolidates rapid-cut high-energy non-lipsync bursts into 2-3 shared A/B/C coverage takes at planning time and intercuts them back onto the original beat-locked cut points at assembly, cutting GPU renders without changing the edit rhythm; `video.live_action_color_match` (default `true`) non-destructively matches AI cutaway clips' exposure, white balance, black floor, and sensor grain to adjacent live-action clips while leaving live-action clips untouched; `video.color_grade` (`none`, RGB-space Cinema LUT presets `kodak_2383`, `teal_amber`, `neon_noir`, `warm_35mm`, `bleach_bypass`, plus `portra_dusk`, `cinestill_night`, `faded_pastel`, `neutral_film`), `video.film_grain`, `video.paper_grain_strength`, `video.color_drift_correction`, and `video.transition` / `video.transition_seconds` control finishing.
- **SDR BT.709 color:** Every encode (assembly, mix renders, rescaled and silent-audio copies, across `libx264`, `h264_nvenc` and `h264_videotoolbox`) writes limited-range BT.709 color tags, and color grades convert back from RGB with the BT.709 matrix, so players and platforms do not guess the color matrix and shift hues. Untagged sources are read as BT.709; sources tagged with another matrix (for example BT.601) are converted.
- **Continuity chaining & DAG scheduling:** Shots with `continuity: continue` unlock dynamically via a DAG ready-queue as soon as their immediate predecessor finishes (only `reframe` chains split waves in multi-kind runs, with `POST /free` between phases), extracting exact handoff frames (`RetryStrategy.HANDOFF`, zeroed head handle) from the last frame the preceding clip plays at assembly. When that clip does not exist yet (for example after `mvd stills` alone), the `continue` still waits and is taken by the next `mvd videos` or `mvd run`; a `continue` shot that ends up with a newly generated still (after a reviewer sends the handoff back) is assembled as a plain cut.
- **Automatic audio & motion QA:** `mvd analyze`, `mvd assemble`, and `mvd audio-qc` measure streaming ITU-R BS.1770-4 LUFS loudness, 4× True Peak, and splice clicks (`Analysis.broadcast_qa`), plus pre-spend lyric alignment diagnostics (`Analysis.alignment_warnings`). `VideoQC` automatically logs advisory `join_continuity` (on `continue` joins) and `beat_motion` telemetry, supports optional two-pass blind-observer VLM judging (`qc.vision_blind_observer`), targeted in-place still repair (`retry.in_place_repair`), and Smart Cutaway Rescue (`retry.smart_cutaway_rescue`).
- **Stills gate videos:** No video time is spent on a still that has not passed QC or been approved by a person.

**Prompt text lives in two places:** `src/mvdirector/planning/prompts.py` and `src/mvdirector/qc/vision.py`.

---

## Reference Sheets, Turnaround Videos, Plates & Props

Stills only look like one series if every shot starts from the same approved images. `mvd stills` and `mvd run` refuse to start while any locked asset needed by the selected shots is missing (`--skip-preflight` overrides).

### Global Exclusions ("Never Show")

List subjects, props, or motifs that must never appear with `mvd brief --exclude` / `mvd plan --exclude` (repeatable), `inputs.exclusions` in `project.yaml` (alias `do_not_show`), or an `Exclusions:` / `Do not show:` / `Never show:` section in `style.md`. They are merged and deduplicated into `visual_bible.exclusions`, written into the bible `rules` ("Never show X in any shot…") and `negative_prompt`, added to every still, video, plate, and prop negative prompt, and passed to `vision_spec` as explicit exclusions.

### Character Reference Sheets & Turnaround Videos

A reference sheet has four panels (front, profile, three-quarter, and macro face detail) on a plain studio background:

- **Layouts & background:** `reference.layout` supports `row` (4x1), `grid` (2x2), `columns` (1x4), or `headless_3panel` (three full-body/costume views without a macro face panel, useful for masked/non-human characters or body-only turnarounds); `reference.background` supports `white` or `grey` (neutral mid-gray avoids white-halo bleed on dark hair and clothing).
- **Invariants, viewer-side asymmetry & derived characters:** `Character.invariants` lists non-negotiable traits (hair style and color, signature details) carried across every costume and written into every still prompt as `Always: ...`, for each character in the shot, and into the base reference sheet (regenerate the sheet after editing; derived variant sheets ignore them). Unilateral anatomical left/right traits (e.g. a mark on one cheek or an earring on one side) are automatically translated into pure viewer-side per-panel placement with Front↔Back mirror swaps (`rewrite_sheet_asymmetry_for_viewer`) so turnaround sheets stay consistent without conflicting left/right instructions. Stylized/non-human characters keep their locked reference proportions rather than receiving human `"~7.5 heads tall"` scale cues. Use `invariants` for anything that drifts between stills: in a two-shot the second character gets only one reference image, so the text is what holds their look. For alternate ages, personas, or close variants of an existing character, set `Character.parent_character` or run `mvd reference generate --from-character <id>` to edit from the parent's locked sheet rather than generating from scratch.
- **A/B candidate variety:** With `--count` above 1, Candidate 1 of every reference-sheet and set-plate batch keeps the canonical prompt, and Candidates 2+ append a distinct art-direction, casting, or wardrobe-styling take (each still on its own sequential seed). Derived states and characters keep the face locked and vary only the wardrobe; derived sets keep camera and architecture locked and vary only the lighting; spot plates edited from their wide plate vary only the framing so the pair still cuts together; `headless_3panel` sheets vary only the wardrobe; and characters with `invariants` get a guard so no take overrides them. Unmodified starter `inputs/lyrics.txt` / `inputs/style.md` templates are ignored by `analyze`, `plan`, and transcription, so their placeholder text never reaches the Director LLM or Whisper.
- **Costume states:** The base sheet comes from `t2i`; later wardrobe states (`mvd reference generate --state <id>`) edit the locked base sheet (`still`) changing only the clothes, without re-describing the face. Lock a single portrait photo with `--single`.
- **Seeding from real photos (`mvd reference seed <photos...>`):** Builds a sheet from 1–10 angle photos (`--angle front|profile|three_quarter|face|back`, one per photo). By default the photos are composed into a sheet and locked directly as panels; `--generate` instead sends them to the `still` workflow (as `reference_image`, `reference_image_2`, … when bound, otherwise as one collage) to synthesize a clean turnaround, including an inferred back view (`--back`). EXIF rotation is applied, and only re-encoded, metadata-free copies are uploaded to ComfyUI. A seeded `back` panel is preferred on rear-view shots.
- **Silent turnaround reference videos:** Workflows that bind `reference_video` can receive a locked 360-degree expression/turnaround clip generated via `mvd reference video` and locked with `mvd reference lock-video` (`--force` locks even if its QC sidecar failed). Set `reference.reuse_base_turnaround_for_states: true` to reuse the base state's turnaround video on derived costume states when a state-specific video is not locked.
- **Turnaround sheet cross-panel QC (`api.audit_reference_sheet`):** Audits generated 4-panel reference sheets before locking to catch cross-panel headwear/hood, accessory, and wardrobe contradictions (validating symlinks, decodable images, and layout allowlists).
- **Panel cropping & multi-angle identity:** `mvd reference lock` cuts the sheet into `front`, `profile`, `three_quarter`, and `face` panels. The `front` panel feeds `reference_image` (plus optional `reference_profile`, `reference_three_quarter`, `reference_face`, and `reference_image_2`, `reference_image_3`, … for multi-character/band shots). On a solo shot whose `still` workflow binds `reference_image_2` but not `reference_face`, the `face` panel goes into `reference_image_2` so the edit model sees both the full-body costume and a close facial reference, and the prompt names each picture's role; rear-view shots without lip-sync, stylized close-ups requesting upper headroom, silhouettes, and effective `WIDE` shots (reconciled via `effective_shot_framing`) drop extra studio turnaround/face panels without breaking `slot_priority` graph alignment so frontal crops do not fight environmental framing. Shots staged in side profile ("in profile", "side profile", "profile view") lead with the `profile` panel (then `three_quarter`, then `front`), explicit three-quarter performance shots lead with the `three_quarter` panel, and close-up hands-only inserts skip the `face` panel. The identity check averages `face`, `front`, and `three_quarter` embeddings, and `VisionJudge` inspects the whole sheet.

### Set Plates & Hero Props

- **Set plates (`mvd plates generate` / `mvd plates lock`):** Empty-location plates use an optical lens limitation block (single tack-sharp mid-depth focal plane, progressive optical falloff, highlight bloom) so backgrounds read like photographed locations rather than uniform CGI. Outdoor/exterior sets automatically strip indoor-only practical lighting fixtures (table lamps, chandeliers, fireplaces, etc.) from global `visual_bible.lighting` unless requested by that set's description.
  - **Derived, embedded & dual plates:** Use `SetDesign.parent_set` or `--from-set <set>` to derive a variant lighting/angle plate from an existing locked set (All-Sets generation defers unlocked derived plates until their parent set is locked). Use `--style-ref <image>` to seed a plate from an external style reference, or `--embed-set <set>` to place an already-locked set inside a screen/window/portal of a new set. Use `mvd plates generate --dual` to generate paired wide-room + close-up spot plates, and `mvd plates lock <wide> --spot <spot> --set <name>` to bind `set_spot_image` alongside `set_image`.
  - When `still` binds `set_image`, each singer still receives its set's locked plate as a second reference image.
  - **Set dressing (`SetDesign.set_dressing`):** static environmental and tabletop items (lamps, mugs, menus) that belong to the location rather than to a shot. The planner keeps them separate from interactive hero `props`, and any item not already named in the set description is added to plate prompts so it is baked into every plate of that set.
- **In-place plate edits (`mvd plates edit --set <name> --instruction "..."`):** Changes one thing on a locked plate (move a lamp, add a chair) through the `still` edit workflow while keeping framing, perspective, architecture, lighting and film stock. `--angle wide|reverse|side|detail` edits one turnaround panel instead of the main plate. `--mask <image>` limits the edit region when the workflow binds `mask_image` (otherwise the mask is dropped with a warning), and `--markup <image>` passes an annotated copy as `markup_image` (or in place of the source plate when the workflow has no `markup_image` input). The first candidate is locked over the existing plate or panel unless `--no-lock` is given; `--count` renders more candidates.
- **Multi-angle set turnarounds (`mvd plates turnaround --set <name>` / `mvd plates lock-turnaround <image> --set <name>`):** From a locked plate, the `still` workflow renders a 2x2 sheet of the same location (`wide`, `reverse`, `side`, `detail`), cropped into `SetDesign.panels`. Each shot gets the panel matching its `plate_angle` override, or else its prompt cues (reverse angle, over-the-shoulder, side view, detail/insert) and framing, falling back to the main plate.
- **Hero props (`mvd props generate` / `mvd props lock`):** Lock recurring objects (`assets/props/<prop>.png`); `planning.max_props` (default `3`, configurable `0..30`) controls how many hero props the Visual Bible may declare. During generation, `ShotRunner` performs **priority-ordered generic N-slot binding** (`lead > set > secondaries > props`), binding `prop_image`, `prop_image_2`, … `prop_image_N` and secondary character panels (`reference_image_K_face`) up to whatever slots the workflow template accepts, and aligning `@imageN` tags in composed prompts when `reference_notation: tags` is enabled. Props explicitly excluded or destroyed-to-remains in a shot (`is_prop_excluded_or_destroyed`) are dropped automatically across planning, prompts, reference binding, and Vision QC; attached prop references enforce single-instance wording, and `ShotRunner` automatically unbinds conflicting/duplicated prop references on retry after 2+ failed still attempts citing prop conflict or duplication (while keeping prop refs for Vision QC).
- **Pre-spend reference coverage lint (`mvd assets --lint`):** Before spending GPU time, `lint_reference_coverage` scans shot prompts and continuity notes with a zero-LLM noun-phrase extractor (filtering cinematography terminology false positives), matches against declared characters/sets/props, and suggests `mvd props` / `mvd plates` commands. A declared but unlocked character, set or prop is flagged once it appears in `>= 3` shots or across `>= 2` song sections. An undeclared noun is only a guess at a hero object, so it must recur more: in `>= 3` shots *and* across `>= 3` sections (`undeclared_min_shots` / `undeclared_min_sections` on `lint_reference_coverage` and `api.lint_assets`). A word only counts as a noun once some prompt uses it in a closed noun phrase ("beside a brass lantern."), which keeps verbs and camera directions out of the report. Undeclared findings must first be added under `visual_bible.props` (or `visual_bible.settings`) in `manifest.json`, since the generate commands only accept declared entries.

```mermaid
flowchart LR
    Manifest["manifest.json (VisualBible + Shots)"] --> Lint["lint_reference_coverage (zero-LLM)"]
    Lint -- "Recurring undeclared nouns" --> Warn["Pre-Spend Findings + mvd props/plates hints"]
    Manifest --> Slots["Priority Ref Binder"]
    Slots --> P1["1. Lead character panels"]
    Slots --> P2["2. Set plate / turnaround panel"]
    Slots --> P3["3. Secondary cast + face panels (reference_image_K_face)"]
    Slots --> P4["4. Hero props (prop_image .. prop_image_N)"]
    P1 & P2 & P3 & P4 --> Prune["WorkflowTemplate Optional-Slot Pruning + @imageN Tags"]
```

### Matching Detail to Shot Size

Small details (a mark under one eye, jewelry, cuffs) do not resolve in a wide shot. The planner keeps them to close-ups, and the vision judge is told what can be judged at each framing so wide shots are not failed for invisible details.

---

## 3D Blocking Previz (`mvd previz`)

When standard I2V struggles with complex camera choreography (orbits, push-throughs, crane moves), `mvd previz` generates a deterministic Blender/procedural 3D blocking clip (`previz_video`) to guide the video model:

```bash
mvd previz generate --shot s004
mvd previz refine --shot s004 --feedback "push in faster on the last bar"
mvd previz lock assets/previz/s004_candidate_01.mp4 --shot s004
```

Each candidate persists its `.plan.json` alongside the `.mp4` so `mvd previz refine` can adjust camera keyframes iteratively before locking.

Generating or locking previz also saves the clip's first frame as `assets/previz/<clip>_frame.png` (`Shot.previz_frame`). When a shot has no manual `sketch_image`, that frame is bound to the still workflow as its framing sketch, and the previz stand-in mapping becomes the sketch guidance, so stills and video start from the same blocking. The planner's `camera_side`, `look_direction` and `ots_shoulder` are passed to the previz planner too.

---

### Framing Sketches (`mvd sketch`)

`mvd sketch attach <image> --shot <id>` stores a rough framing/blocking drawing as `assets/sketches/<id>.png` (`Shot.sketch_image`); `--analyze` asks the vision LLM for a one- or two-sentence blocking summary (`sketch_guidance`) that is added to the still prompt, and `--reset-still` sends the shot back for regeneration. Replacing a sketch clears guidance written for the old one. The sketch is also shown to the previz planner. `mvd sketch clear --shot <id>` removes it.

## Draft Previews, Upscaling & Multi-Cut Montage

- **Draft Mode & Canary Smoke Test (`--draft`, `--canary`):** Pass `--draft` to `mvd stills`, `mvd videos`, or `mvd run` to render at reduced draft resolution (with draft-aware QC) before spending full GPU/API credits; `mvd assemble --draft` preserves native draft clip resolution rather than upscaling draft takes to full output dimensions. Pass `--canary` to `mvd run` or `mvd videos` to run a 1-shot end-to-end smoke test on a single representative hero shot before committing to the full batch.
- **Upscaling (`mvd upscale`):** Promotes approved or selected video clips through your `upscale` ComfyUI workflow (`upscaled_path` in the manifest), computing `scale_multiplier` dynamically. Set `upscale.max_chunk_seconds` (e.g. `10`) to automatically split long clips into chunks for upscaling and rejoin them without audio drift (serialized cleanly on single-endpoint pools and parallelized across multi-GPU pools). Enable `upscale.trim_handles: true` (`upscale.trim_margin_frames`, default `3`) to trim unused handle frames before upscaling and record `AssetState.upscaled_window` for assembly; trimming simulates the exact assembly edit, so it stays on with `assembly_intercut`, multi-take coverage, xfade transitions and cross-FPS (`i2v_fps`) clips. `mvd assemble` automatically prefers `upscaled_path` when present (and supports `video.letterbox_aspect: "21:9" | "2.39:1"` for anamorphic framing).
- **Dance, FLF2V & driving-video retiming:** Configure optional `motion_transfer`, `flf2v`, and `dance` workflow slots (or declarative profiles). Per-shot `driving_video` inputs automatically tempo-retime and beat-align to the song BPM (`video.driving_video_retime: true`, `driving_video_min_tempo_ratio`, `driving_video_max_tempo_ratio`, `driving_video_loop_mode`), and opt-in `video.auto_generate_end_frames: true` synthesizes matching FLF2V target end-pose stills (`assets/stills/{shot_id}_end.png`) right after the starting still passes on eligible non-lipsync first/last-frame and dance shots.
- **Post-still skin restoration (`skin_fix`):** When `skin_fix.enabled: true` and `comfy.workflows.skin_fix` is configured, stills pass through a framing-scaled (`skin_fix.strength_by_framing`) skin-texture restoration step before video generation.
- **Storyboard contact sheets (`mvd draft-grid`):** Renders one 2x2 or 3x2 sheet per contiguous section (`--section`, `--shot`, `--layout auto|2x2|3x2`) to `assets/draft_grids/`. `--mode stills` (default) slices it into one draft still per shot, `r2v` renders one montage clip per sheet and cuts it into per-shot clips (setting `allow_cuts`), `both` does both, and `sheet` only renders the sheet. Panels are recorded as passed attempts unless `--run-qc` runs image QC on them, and any earlier review decision on those shots is cleared. Finished sections are saved even if a later section fails; sheets are reused unless `--overwrite`.
- **Multi-cut montage (`allow_cuts`):** By default, shots are single continuous takes (`motion_single_take`). Enable `planning.allow_multicut_shots: true` (or set `allow_cuts: true` on individual shots in `manifest.json`) for dynamic multi-angle montage clips; `VideoQC` relaxes temporal cut-density penalties on those shots.
- **Prompt contradiction checks:** Each composer resolves one intent per shot (`resolve_still_intent` / `resolve_motion_intent`: framing, face visibility, camera, cut mode, mouth) with explicit precedence, and every appended clause is tagged with the values it asserts; `find_clause_conflicts` and combinatorial tests guarantee no two clauses disagree. During planning the glitch guard also rewrites prose that fights the plan (`lint_shot_intent`): lip-sync stills staged with the face hidden (backlit silhouettes stay supported), plus framing/camera mismatches against the planner's self-reported `prompt_labels`. `planning.audit_composed_prompts` (`off` default, `log`, `rewrite`) adds an LLM backstop that extracts verbatim claims from each composed prompt; code drops claims not found in the prompt, flags axes with two values, and rewrites only prose-caused conflicts.

---

## Parallel Generation (`comfy.max_concurrency`)

By default `comfy.max_concurrency` is `2` so GPU rendering overlaps with background quality checks even against a single ComfyUI server (set `1` for strictly sequential execution). Set `comfy.max_concurrency` (1–64) in `project.yaml`, or pass `--concurrency N` / `-j N` to `mvd stills`, `mvd videos` or `mvd run`, to run up to N GPU renders in parallel while a separate QC thread pool evaluates completed outputs concurrently without blocking GPU slots. Chained one-take shots (`continuity: continue` / `reframe`) unlock dynamically via a DAG ready-queue as soon as their immediate predecessor finishes, while the run budget and manifest writes stay synchronized.

Raising `max_concurrency` further pays off when the endpoint can execute jobs side by side: a serverless ComfyUI endpoint that fans requests out to several workers, or a custom `ComfyEndpointProvider` (library API) that leases a different GPU pod per shot. Against a single local ComfyUI, which executes one prompt at a time, the default of `2` keeps one next prompt queued while earlier outputs run SyncNet/MediaPipe/Vision QC in parallel. With the built-in single-endpoint setup all workers share one client, so reference images upload once and the `comfy.min_free_vram_gb` check runs once per phase. Stopping a parallel run with Ctrl-C waits for the renders already queued on ComfyUI to finish.

## Quality Checks & Automatic Regeneration

A failed **hard** check rejects the attempt outright. Otherwise the attempt passes when the weighted average of its scores reaches `qc.pass_score`.

**Stills**

| Check | Hard | What it measures |
|---|---|---|
| `dimensions` | yes | Aspect ratio and minimum resolution |
| `sharpness` | no | Laplacian variance |
| `face_present` | yes | A face is detected (singer shots; MediaPipe by default). Skipped, with `face_framing` and `identity`, on silhouette shots, overhead wide shots, close-up hands-only performance inserts, stylized/non-human characters whose locked reference sheet itself does not trigger the detector, and 0-face distant wide or intentionally obscured/head-down `PERFORMANCE` shots (deferring to Vision QC while preserving strict `LIPSYNC` face enforcement and oversized foreground cutout detection whenever a face is detected) |
| `face_framing` | lip-sync or oversized: yes | Face height within `[min_face_fraction, max_face_fraction]` for the shot's framing (catches tiny mouths and oversized/squashed foreground figures in wide/medium shots; borderline `10.5%–14%` `WIDE` framing softens to advisory when Vision QC confirms both `vision_spec` and `vision_artifacts`) |
| `no_people` | yes | Rejects unexpected faces (`>= broll_max_face_fraction`) in `broll` cutaways |
| `identity` | yes | Face-embedding similarity to the shot's reference sheet (`qc.face_backend: insightface` only; skipped by default in favor of `vision_character`) |
| `vision_spec` | yes | Observe-first Vision LLM (`vision_spec_hard_min`, emitting `observed_summary` and `defect_scope` `localized`/`structural` with static `PROJECT BIBLE & RULES` hoisted first for prompt caching): framing, set, environmental scale, action, production rules, and explicit exclusions (`no minute hand`, `no people`) |
| `vision_artifacts` | yes | Vision LLM (`vision_hard_min`): hands, limbs, faces, anatomical height-to-width / head-to-body proportions (scoped to realistic styles), prop fusion/duplication/malformed focal geometry, garbled text, watermarks, and overlaid typography (title cards, opening credits, subtitles, captions) even when clean and legible; exempts requested synchronized choreography and intentional strobe/stage lighting |
| `vision_character` | yes | Vision LLM, shown the reference sheet: same person, correct costume for the shot's wardrobe state, marks on the correct side (detail expectations scaled by framing) |

**Videos**

| Check | Hard | What it measures |
|---|---|---|
| `dimensions`, `duration` | yes | Usable file, long enough for the shot plus its handle |
| `temporal` | static or cut: yes | Frozen clips, abrupt scene changes (relaxed for `allow_cuts` montage shots), flicker (evaluated after skipping any leading `Attempt.preroll_seconds`) |
| `face_presence` | yes | Face tracked through the clip (lip-sync shots) |
| `lipsync` | advisory | Mouth-to-vocal sync within `qc.video.lipsync_max_lag_seconds` (skipped when the router renders a shot silent due to `MOUTH_HIDDEN_VIDEO_ROLES` or rear-view/silhouette prompts): either MediaPipe mouth-opening vs. vocal-loudness correlation (`qc.lipsync_backend: mediapipe`, default) or ByteDance LatentSync `stable_syncnet.pt` cosine similarity + MediaPipe face cropping (`qc.lipsync_backend: stable_syncnet`); a weak score sends the shot to review (`lipsync` reason) unless `qc.video.lipsync_blocking: true`; under `stable_syncnet`, a correlation below `qc.video.lipsync_severe_hard_min` (default `0.35`, `0` disables) is always a hard failure |
| `identity` | yes | Median similarity to the portrait across sampled frames |
| `vision_spec`, `vision_artifacts`, `vision_character` | as above | Vision LLM on frames sampled across the clip (skipping leading `preroll_seconds`): checks temporal morphing, severe unintended zoom-in/scale drift on static cameras, and spontaneous unrequested emissive/neon surface glow, while exempting Frame-1 inherited static traits, requested choreography, and intentional strobe lighting |

Checks that cannot run (missing extra, wide framing, silent slice) are recorded as `skipped` with a reason, so the manifest always shows what was and was not verified. Vision checks are the exception when the vision model errors: the asset could not be verified, so `vision_spec` is recorded as a hard failure with detail `vision unverified: <reason>` and `metrics.vision_unverified: 1.0` rather than skipped (only `qc.vision_enabled: false` or a model without image input skip them). Unverified failures are excluded from still repair, prompt rewrites, profile escalation and model-limit detection, and once the vision judge is off for the run such assets go to review with `exhausted_reason: vision_unverified` instead of being regenerated. With `qc.skip_vision_on_hard_fail: true` (the default), `VideoQC` runs fast deterministic checks first and skips `VisionJudge` (recording `vision_fast_failed`) whenever a deterministic hard check has already failed. Every `mvd run`, `mvd stills`, and `mvd videos` prints which checks are active or skipped at startup.

### Retry Ladder, Opening-Hook Priority & Keep-Still Gate

Applied per asset (`retry.strategies`) until one attempt passes or the shot's attempt budget (`retry.max_attempts`, plus `retry.opening_extra_attempts` for shots starting within `planning.opening_seconds`, default `8.0s`) is exhausted. The same budget, opening bonus included, is granted again whenever a shot is rejected or otherwise reset for regeneration:

1. `new_seed`: same prompt, new seed (used first on stochastic artifact/sync failures).
2. `rewrite_prompt`: the LLM rewrites the prompt from the QC failure reasons and fix hints, replacing backfiring `'no <part>'` phrasing with affirmative visual descriptions (jumped to immediately on Attempt 2 when `vision_spec`, `no_people`, or `face_framing` fails).
3. `adjust_params`: applies `retry.adjust_params` (for example more steps).

```mermaid
flowchart TD
    Shot["Pending Shot"] --> OpenCheck{"shot.is_opening\n(start < planning.opening_seconds)?"}
    OpenCheck -- "Yes" --> OpenBudget["Budget = max_attempts + opening_extra_attempts\nQC margin += qc.opening_threshold_margin"]
    OpenCheck -- "No" --> StdBudget["Budget = retry.max_attempts"]
    OpenBudget & StdBudget --> Pin{"planning.pin_character_details?"}
    Pin -- "Yes" --> PromptPin["Pin character invariants & traits\nin still + motion prompts"]
    Pin -- "No" --> PromptBase["Standard composed prompts"]
    PromptPin & PromptBase --> Gen["Generate Attempt (Still or Video)"]
    Gen --> Gate{"Passes QC Gate?"}
    Gate -- "Yes" --> ReviewCheck{"Opening shot or\nlight-mode sample?"}
    ReviewCheck -- "Yes" --> QueueRev["Queue Review (ReviewReason.OPENING / sample)"]
    ReviewCheck -- "No" --> Done["Accepted"]
    Gate -- "No" --> AttemptsLeft{"Attempts remaining?"}
    AttemptsLeft -- "Yes" --> KeepStill{"Video failed &\nkeep_still_on_video_fail?"}
    KeepStill -- "Yes" --> VideoRetry["Keep approved still;\nretry VIDEO only (next RetryStrategy)"]
    KeepStill -- "No" --> NextStrat["Advance RetryStrategy\n(new_seed -> rewrite_prompt -> adjust_params)"]
    VideoRetry & NextStrat --> Gen
    AttemptsLeft -- "No" --> Exhaust["Keep best attempt &\nQueue for Human Review"]
```

- **Opening-hook priority:** `Shot.is_opening` is computed from `shot.start < planning.opening_seconds` (no schema migration). Planner prompts prioritize striking lead/motif framing in the opening window, QC optionally tightens thresholds by `qc.opening_threshold_margin`, and `ReviewReason.OPENING` ensures opening shots surface in review (including `light` mode).
- **Keep approved stills on video failure (`retry.keep_still_on_video_fail: true`):** Video retries and human video rejections preserve an already-approved still rather than regenerating it from scratch. Set it to `false` to restart from the still instead: a rejected or exhausted video then sends both the still and the video back to pending, and the next run renders a new still followed by a video made from it. A shot restarts this way at most `retry.max_still_restarts` times (default `1`, `0` disables it, counted in the manifest's `Shot.still_restarts`); after that, an exhausted video keeps its best attempt and is queued for review.
- **Restart from a new still on a character miss or Frame-1 video defect (`retry.restart_still_on_character_fail: true`, `retry.restart_still_on_frame1_defect: true`):** when the first video attempt from a still fails the hard `vision_character` check — or fails Vision QC due to a defect already present in frame 1 (`VisionVerdict.frame1_defect`, such as an excluded element or duplicated hero prop) — the shot regenerates its still (with the failure noted as direction, never overriding `accepted_by_reviewer` stills or `CONTINUE` handoffs) instead of spending its remaining video retries animating a broken starting frame. Both share the `retry.max_still_restarts` cap. Whenever a still is replaced (these restarts, `keep_still_on_video_fail: false`, a rejected still, `mvd regenerate-still`, a sketch reset, or a fallback conversion), the clips made from the old still stay in the manifest as history but are never selected again (`AssetState.superseded_through`). If an automatic still restart can no longer run because its attempts are used up or a model limit was hit, and no earlier still passed QC, the still is marked `exhausted` with its best attempt kept and the shot goes to review; a failed still is never passed automatically, and a repeated identical error (such as a missing model) stays pending so the next run retries once it is fixed.
- **Pin character details (`planning.pin_character_details: true`):** Keeps non-negotiable character traits pinned into both still and motion prompts across retries.
- **Bounded interactive redos, clean ladder resets & plateau bailout:** `retry.interactive_redo_attempts` (default `2`) caps the extra attempts granted per interactive redo (`api.reject(..., attempts=...)`), and `AssetState.reset()` clears stale `param_overrides` while advancing `AssetState.strategy_reset_through` so reviewer-initiated redos restart the retry ladder and plateau detector cleanly while keeping prior attempts eligible as fallback unless superseded. During autonomous retries, `RetryPolicy.is_plateaued()` stops burning bonus retries once all configured strategies are exhausted and consecutive attempts stall on the exact same hard check(s) with `< 0.03` score gain. Transient serverless/transport errors (`TIMED_OUT`, `ETIMEDOUT`/`ECONNRESET`, `RemoteProtocolError`, HTTP `429`/`502`/`503`/`504`) reset same-error streaks cleanly instead of tripping deterministic failure guards.
- **Explicit & automatic still fixes:** `mvd repair-still <shot> -i "<edit>"` edits the shot's current still in place (`repair_still`: keep composition, framing, and identity; apply only the edit) through a workflow that binds `reference_image`, and a repair that does worse on QC than its source is marked regressed and never selected over it. Automatic `in_place_repair` routes `defect_scope: structural` failures (including plain studio backdrop bleed) and no-op score-only failures (with no `fix_hint`) to fresh regeneration instead of in-place editing, while allowing in-place repair on localized defects and moderate `vision_character` drift (`score >= 0.25`). `mvd regenerate-still <shot> --strategy recreate [-i "<note>"]` renders the still from scratch, using the note as rewrite direction. Both reset the shot's video and review.

When attempts run out, the best-scoring attempt is kept and the shot is queued for review. A failed ComfyUI job counts as an attempt; an unreachable server or cooperative cancel (`ComfyCancelledError`) stops the run without burning attempts. `retry.max_generations_per_run`, `retry.max_gpu_seconds_per_run`, and `retry.max_wall_seconds_per_run` cap total spend per run (stopping new dispatches while letting already-budgeted in-flight renders finish and save cleanly).

### Calibrating the Quality Checks & Attempt Statistics

1. Generate a batch, then label clips good or bad by eye. Approve and reject them in the review UI, or write a CSV with `shot,kind,attempt,label` rows.
2. Run `mvd calibrate` (or `mvd calibrate --labels labels.csv`). For every recorded metric it prints the cut that best separates your good and bad labels, the balanced accuracy of that cut, and the `project.yaml` key it belongs to. A balanced accuracy near `0.5` means the metric does not separate your clips; leave that threshold alone.
3. Run `mvd qc-report` (or `mvd qc-report --markdown`) to see per-check pass, fail, and skip counts with skip reasons, plus **rejection-aware attempt statistics** (`report.attempt_stats(manifest)`: mean attempts per passed still/video split by shot type, the p90 attempt count and its multiplier over the mean, and the human-reject rate: the share of reviewed shots a reviewer rejected at least once, read from the durable `Shot.rejection_count` because `Review.decision` is cleared whenever a shot regenerates).
4. Run `mvd clean --retention-days <N>` to prune superseded attempts older than `N` days while preserving every selected, approved, and active asset.

By hand, compare your labels with the `metrics` recorded on each check in `manifest.json` and tune thresholds under `qc.image` and `qc.video` in `project.yaml` (all fields and defaults are in [`src/mvdirector/config.py`](../src/mvdirector/config.py)).

The lip-sync score assumes the mouth opens when the voice is loud. It is reliable on close and medium shots of clearly sung lines and weaker on mumbled, heavily processed, or very fast vocals. In a manual comparison on sung vocals (9 clips judged by eye), it did not separate in-sync from out-of-sync clips, so it is advisory by default: a weak score queues the shot for review with the score shown instead of failing and retrying it. Set `qc.video.lipsync_blocking: true` to make it a hard check. By default `qc.video.lipsync_max_lag_seconds` is `0.25` (±6 frames at 24 fps) so small workflow AV offsets do not trigger a cliff of failures; tighten it (e.g. `0.125`) if your workflow is tightly aligned, or widen it (e.g. `0.35`) if your encoder adds constant latency.

#### Measuring a lip-sync backend, and decoy scoring

`mvd bench lipsync -p <project> -b stable_syncnet` measures, without labels, whether a backend can tell each rendered singing take's own vocal from the other singing shots' vocals. A backend that measures sync ranks the own vocal first; one that does not ranks it at chance (rank percentile 0.5). It scores a single face per take, so two-shots can read lower than in QC, which keeps the best face. On the 55 singing takes of one 71-shot music video:

| | MediaPipe | StableSyncNet |
|---|---|---|
| Mean rank percentile of the own vocal (0.5 = chance) | 0.51 | 0.82 |
| AUC, own vs wrong vocals | 0.56 | 0.75 |
| Own vocal passes `lipsync_min` 0.40 | 42% | 95% |
| A wrong vocal passes `lipsync_min` 0.40 | 35% | 76% |

SyncNet separates right from wrong audio, but its absolute score shifts from shot to shot, so no single `lipsync_min` works: at 0.40 it accepts most wrong vocals, and at 0.60 it rejects most right ones. Decoy scoring compares each clip with itself instead. Set `qc.video.lipsync_decoy_shifts` (seconds, each greater than `lipsync_max_lag_seconds`; for example `[0.6, 0.9, 1.2, 1.5]`) and the clip is also scored against its vocal circularly shifted by each amount. It passes only when the real vocal beats the best shifted copy by more than `qc.video.lipsync_decoy_margin` (default `0.0`), and `decoy_best` and `decoy_margin` are recorded on the check's metrics either way. Shifts within the lag window of either end of the clip are skipped. On the same project with those four shifts, SyncNet plus decoys passed the own vocal 75% of the time and a wrong vocal 29%; at a flat threshold with the same own-vocal pass rate, about half of wrong vocals pass. Of the takes a person had confirmed in sync but MediaPipe had rejected, 96% passed. Decoys multiply lip-sync scoring time by one plus the number of shifts (about one second per score for SyncNet on a GPU). Run `mvd bench lipsync -d 0.6 -d 1.2 ...` on your own renders before making the rule blocking.

---

## Review Modes

Set `review.mode` in `project.yaml` or pass `--review-mode light|strict`. QC and retries behave identically in both; the mode only decides what reaches you.

| | `light` (default) | `strict` |
|---|---|---|
| Shots that ran out of attempts | Queued | Queued |
| Shots that passed QC | A deterministic sample is queued | Not queued |
| Assembly | Waits for decisions on queued shots | Waits only for exhausted shots |

The `light`-mode sample contains every close-up (`closeup_rate`), a share of other shots (`other_rate`), every shot that needed a retry, and every shot that passed narrowly. Rejecting a shot escalates its shot type: all other shots of that type are queued too. Switching modes never discards a decision you have made.

In `mvd review` (or with `mvd approve` / `mvd reject --note "..."`), you can approve a shot, redo its video, or redo its still and video. Your note becomes direction for the next attempt; pass `--remember` on `mvd reject` to persist the note as a project-wide rule (`planning.learned_rules` in `manifest.json`, up to 20 rules). For targeted fixes without full regeneration, `mvd repair-still` supports `--mask` (binary mask) and `--markup` (annotated reference image). For a still that ran out of attempts, `mvd approve --still` accepts the best one so its video can be generated.

---

## Long-Form Mix Mode (`mode: mix`)

For 30-to-90+ minute continuous DJ or background mixes, initialize or configure the project in mix mode (`mvd init --mode mix <dir>` or `mode: mix` in `project.yaml`):

- **Tracklist & cue ingestion (`inputs.tracklist` or `--tracklist`):** Supports JSON/YAML (including WeaveShift setlist exports), `.cue` sheets, and plain-text timestamp lists (`00:00 Artist - Title`), or falls back to `mix.default_segment_seconds` (240s) chapters snapped to low-energy mix dips. JSON/YAML track entries may also include an optional `lyrics` (or `lyric_excerpt` / `lyrics_excerpt`) field to ground each chapter's visual theme and loop prompts in the track's imagery.
- **Windowed analysis & per-chapter visual themes:** `mvd analyze` measures per-chapter BPM, downbeat offset, and normalized energy in bounded memory without requiring vocal stems or lyrics. `mvd plan` assigns 1 uninhabited visual environment (`MixChapter`) and `mix.clips_per_segment` (2–3) loopable `broll` units per chapter (`t2i` + `i2v` when `mix.visual_source: clips`, or `t2i` hero stills with camera drift when `mix.visual_source: stills`).
- **Seamless circular loops, HUD, & incremental segment caching:** `mvd assemble` crossfades each chapter's loop units into a circular cycle (`mix.xfade_seconds`), applies optional BPM/downbeat-synced subtle visual pulse (`mix.beat_pulse`), composites an anti-aliased track title/watermark/spectrum HUD card (`mix.hud`), and caches each rendered chapter under `assets/segments/<chapter_id>.mp4` (+ `.mp4.json` input stamp). Re-running `mvd assemble` (or targeting `--chapter ch03`) stream-copies unchanged chapters in seconds, embeds MP4 chapter markers, and writes a YouTube-ready `<output>.chapters.txt` sidecar.
