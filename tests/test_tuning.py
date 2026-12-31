# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Tests for track profiling and automatic parameter tuning (`mvdirector.tuning` / `mvd tune`)."""

from __future__ import annotations

import sys
import types
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from typer.testing import CliRunner

from mvdirector import api as api_mod
from mvdirector import cli as cli_mod
from mvdirector import tuning
from mvdirector.audio import lyrics as lyrics_mod
from mvdirector.audio.analysis import analyze_project
from mvdirector.audio.prepare import prepare_project
from mvdirector.audio.stems import StemResult
from mvdirector.config import ProjectConfig, load_config
from mvdirector.errors import ConfigError
from mvdirector.models import Analysis, LyricLine, ShotType, TimeSpan, TrackProfile
from mvdirector.planning.planner import build_manifest
from mvdirector.project import Project


def test_bilingual_suno_track_strips_negative_tags_and_tunes_whisper_and_drops() -> None:
    style = (
        "Dark emotional vocal trance / edgy dance pop, bilingual French and English, "
        "126–128 BPM, moody breathy female vocals, four-on-the-floor kick, "
        "filtered vocal chops on drops, ‑acoustic, ‑male vocals, ‑trap"
    )
    lyrics = (
        "[Intro – whispered, distant]\n"
        "Je cherche encore\n"
        "Still searching\n\n"
        "[Verse 1 – French, sparse and intimate]\n"
        "Dans la pluie ton ombre reste sur le trottoir\n"
        "Mais mes pas continuent dans la nuit sans toi\n\n"
        "[Chorus]\n"
        "I was searching in the dark for the light inside my heart\n"
        "And every heartbeat pulls me through the night\n\n"
        "[Drop – short instrumental with vocal chops]\n"
    )
    profile = tuning.profile_track(lyrics_text=lyrics, style_text=style)
    assert set(profile.languages) == {"en", "fr"}
    assert profile.multilingual is True
    # Negative Suno tags ("-male vocals", "-trap") must not trigger duet or rap!
    assert profile.vocal_mode == "solo"
    assert profile.rap_or_fast_vocal is False
    assert profile.drop_or_chop_heavy is True
    assert profile.extreme_vocals is True  # whispered intro

    cfg = ProjectConfig()
    prepare_cfg, whisper_adj = tuning.tune_prepare_config(cfg, lyrics_text=lyrics, style_text=style)
    assert prepare_cfg.whisper_multilingual is True
    assert prepare_cfg.whisper_model == "large-v3-turbo"
    assert {a.key for a in whisper_adj} == {"prepare.whisper_multilingual"}

    all_adj = {a.key: a.recommended for a in tuning.recommend_adjustments(cfg, profile)}
    assert all_adj["video.dynamic_pacing"] is True
    assert all_adj["video.lipsync_min_vocal_fraction"] == 0.35
    assert all_adj["planning.max_lipsync_share"] == 0.30


def test_monolingual_non_english_lyrics_ignore_english_section_tags() -> None:
    # Pure Spanish lyrics with standard English [Verse 1] / [Chorus] section tags.
    es_lyrics = (
        "[Verse 1]\n"
        "En la noche sin ti mi corazón sigue ardiendo en el fuego\n"
        "Por las calles vacías siempre busco todo lo que fuimos\n\n"
        "[Chorus]\n"
        "Pero cuando vuelves conmigo ya nada duele en la sombra\n"
    )
    profile = tuning.profile_track(lyrics_text=es_lyrics, style_text="Latin pop ballad, 96 BPM")
    assert profile.languages == ["es"]
    assert profile.multilingual is False

    # English-only *.en Whisper model is safely upgraded instead of failing validation.
    cfg = ProjectConfig()
    cfg.prepare.whisper_model = "small.en"
    tuned_prepare, _ = tuning.tune_prepare_config(cfg, lyrics_text=es_lyrics)
    assert tuned_prepare.whisper_language == "es"
    assert tuned_prepare.whisper_multilingual is False
    assert tuned_prepare.whisper_model == "large-v3-turbo"


def test_suno_production_and_language_section_cues_do_not_false_trigger_duet() -> None:
    headers = [
        "Pre‐Chorus",
        "Post‐Chorus",
        "Re‐Build",
        "Bridge: Mandarin, almost whispered",
        "Chorus: English, then Mandarin, piano and cello",
        "Breakdown: Piano, airy pad, whispered vocal",
        "Build: snare roll, riser, vocal chop",
        "Bridge: bare percussion, whispered",
        "Chorus: Explosive, gritty, belting from the chest",
    ]
    assert not lyrics_mod.labels_have_multiple_singers(headers)
    assert lyrics_mod.is_hook_section("Post‐Chorus") is False
    assert lyrics_mod.is_hook_section("Chorus: Explosive, gritty") is True

    # Real lettered / gendered / named duet and 3-singer group headers still work.
    assert lyrics_mod.labels_have_multiple_singers(["Bridge: Voice A", "Bridge: Voice B"])
    assert lyrics_mod.labels_have_multiple_singers(["Verse: Elias", "Chorus: Odalie"])
    group_profile = tuning.profile_track(
        lyrics_text="[Verse 1: Jihoon]\nhey\n[Verse 2: Minji]\nyo\n[Chorus: Hana]\ngo\n"
    )
    assert group_profile.vocal_mode == "group"


def test_audio_syllable_rate_drops_instrumental_and_waltz_tuning(
    project: Project, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Rapid syllable rate -> rap_or_fast_vocal, cut_mode='phrases' (from bars), share=0.60.
    beats = [0.5 * i for i in range(48)]
    bars = beats[::4]
    rap_analysis = Analysis(
        duration=24.0,
        tempo_bpm=120.0,
        beats=beats,
        bars=bars,
        bar_intensity=[0.6] * 12,
        vocal_windows=[TimeSpan(start=2.0, end=10.0)],
        lyric_lines=[
            LyricLine(
                text="running through the static every millisecond spitting fire automatic",
                section="Verse 1",
                start=2.0,
                end=4.5,
                timing_source="aligned",
            ),
            LyricLine(
                text="never gonna hesitate accelerate across the barricade tonight",
                section="Verse 1",
                start=4.5,
                end=7.0,
                timing_source="aligned",
            ),
        ],
    )
    rap_profile = tuning.profile_track(analysis=rap_analysis)
    assert rap_profile.rap_or_fast_vocal is True
    assert rap_profile.syllables_per_second is not None and rap_profile.syllables_per_second >= 4.5

    caller_cfg = ProjectConfig()
    tuned_cfg, applied = tuning.tune_config_for_planning(caller_cfg, rap_analysis)
    assert caller_cfg.video.cut_mode == "bars"  # caller config is never mutated in place
    assert tuned_cfg.video.cut_mode == "phrases"
    assert tuned_cfg.planning.max_lipsync_share == 0.60
    assert applied

    # 2. Acoustic instrumental drops (loud non-vocal peak bars on a vocal song) trigger drop tuning.
    drop_analysis = Analysis(
        duration=32.0,
        tempo_bpm=128.0,
        beats=[0.5 * i for i in range(64)],
        bars=[2.0 * i for i in range(16)],
        bar_intensity=[0.35] * 8 + [0.95] * 4 + [0.40] * 4,
        vocal_windows=[
            TimeSpan(start=0.0, end=16.0)
        ],  # bars 8-11 (16-24s) are loud non-vocal drop!
        lyric_lines=[
            LyricLine(text="holding on tonight", start=2.0, end=6.0, timing_source="aligned")
        ],
    )
    drop_profile = tuning.profile_track(analysis=drop_analysis)
    assert drop_profile.drop_or_chop_heavy is True
    drop_cfg, _ = tuning.tune_config_for_planning(ProjectConfig(), drop_analysis)
    assert drop_cfg.video.dynamic_pacing is True
    assert drop_cfg.video.lipsync_min_vocal_fraction == 0.35
    assert drop_cfg.planning.max_lipsync_share == 0.35

    # 3. Instrumental track sets max_lipsync_share=0.0 -> zero LIPSYNC shots in manifest.
    inst_analysis = Analysis(
        duration=16.0,
        tempo_bpm=120.0,
        beats=[0.5 * i for i in range(32)],
        bars=[2.0 * i for i in range(8)],
        bar_intensity=[0.5] * 8,
        vocal_windows=[],
        lyric_lines=[],
    )
    manifest = build_manifest(
        ProjectConfig(), inst_analysis, "[Instrumental]\n", "Cinematic synthwave", llm=None
    )
    assert all(shot.type is not ShotType.LIPSYNC for shot in manifest.shots)

    # 4. auto_tune=False disables all runtime overrides.
    disabled_cfg = ProjectConfig(auto_tune=False)
    untouched, adj = tuning.tune_config_for_planning(disabled_cfg, rap_analysis)
    assert untouched.video.cut_mode == "bars" and adj == []

    # 5. analyze_project honors 3/4 waltz meter hint and populates analysis.track_profile.
    project.write_text(
        "inputs/style.md", "Music style: Dark cinematic waltz, 3/4, 120 BPM, French\n"
    )
    project.write_text(
        "inputs/lyrics.txt",
        "[Couplet 1]\nDans la nuit je marche sous la pluie sans toi\nToujours dans mon cœur\n",
    )
    captured_whisper: dict[str, object] = {}

    class FakeWhisperModel:
        def __init__(self, model_size: str, **kwargs: object) -> None:
            captured_whisper["model_size"] = model_size

        def transcribe(self, audio: object, **kwargs: object):
            captured_whisper.update(kwargs)
            return [], types.SimpleNamespace(language="fr")

    fake_fw = types.ModuleType("faster_whisper")
    fake_fw.WhisperModel = FakeWhisperModel  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "faster_whisper", fake_fw)

    analyzed = analyze_project(project)
    assert analyzed.track_profile is not None
    assert analyzed.track_profile.beats_per_bar_hint == 3
    assert analyzed.track_profile.languages == ["fr"]
    first = analyzed.beats.index(analyzed.bars[0])  # Beat 1 is tracked, not assumed
    assert first < 3 and analyzed.bars == analyzed.beats[first::3]
    assert captured_whisper["model_size"] == "large-v3-turbo"
    assert captured_whisper["language"] == "fr"


def test_prepare_uses_filename_script_hint_when_inputs_are_starter(
    project: Project, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Starter lyrics.txt and style.md are still untouched, but source audio filename has Hangul+EN.
    sr = 22050
    samples = 0.2 * np.sin(2 * np.pi * 220 * np.arange(sr * 6, dtype=np.float32) / sr)
    song_wav = tmp_path / "Tight Leash (타이트 리쉬).wav"
    sf.write(str(song_wav), samples, sr, subtype="PCM_16")
    # Remove fixture's pre-created mix.wav so prepare ingests song_wav cleanly without --overwrite.
    project.path("inputs/mix.wav").unlink(missing_ok=True)
    # Restore starter templates on project fixture.
    for name in ("lyrics.txt", "style.md"):
        starter = (
            Path(__file__).parent.parent / "src" / "mvdirector" / "templates" / "inputs" / name
        )
        project.write_text(f"inputs/{name}", starter.read_text(encoding="utf-8"))

    seen_whisper: dict[str, object] = {}

    class FakeWhisperModel:
        def __init__(self, model_size: str, **kwargs: object) -> None:
            seen_whisper["model_size"] = model_size

        def transcribe(self, audio: object, **kwargs: object):
            seen_whisper.update(kwargs)
            seg = types.SimpleNamespace(
                text="Tight leash 타이트 리쉬", start=0.5, end=3.0, words=[]
            )
            return [seg], types.SimpleNamespace(language="ko")

    class FakeSeparator:
        def separate(self, mix_path: Path, vocals_out: Path, *, drums_out: Path | None = None):
            sf.write(str(vocals_out), samples, sr, subtype="PCM_16")
            return StemResult(vocals=vocals_out, drums=None)

    fake_fw = types.ModuleType("faster_whisper")
    fake_fw.WhisperModel = FakeWhisperModel  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "faster_whisper", fake_fw)
    project.config.llm.enabled = False

    prepare_project(project, audio=song_wav, separator=FakeSeparator())
    assert seen_whisper["model_size"] == "large-v3-turbo"
    assert seen_whisper["multilingual"] is True


def test_yaml_persistence_preserves_comments_env_vars_and_custom_settings(tmp_path: Path) -> None:
    proj_dir = tmp_path / "song"
    api_mod.init_project(proj_dir)
    yaml_path = proj_dir / "project.yaml"

    # Customize max_lipsync_share to 0.70 so default `mvd tune --apply` preserves it.
    raw_before = yaml_path.read_text(encoding="utf-8").replace(
        "max_lipsync_share: 0.35", "max_lipsync_share: 0.70"
    )
    yaml_path.write_text(raw_before, encoding="utf-8")

    (proj_dir / "inputs" / "style.md").write_text(
        "Music style: Bilingual Korean and English K-pop hip-hop rap, heavy EDM drop, 132 BPM\n",
        encoding="utf-8",
    )
    (proj_dir / "inputs" / "lyrics.txt").write_text(
        "[Verse 1]\n오늘밤 we run the city lights\n[Drop]\n",
        encoding="utf-8",
    )

    runner = CliRunner()
    # Dry-run `mvd tune` reports recommendations without modifying project.yaml.
    dry = runner.invoke(cli_mod.app, ["tune", "-p", str(proj_dir)])
    assert dry.exit_code == 0, dry.output
    assert "Recommended adjustments:" in dry.output
    assert "Kept custom values" in dry.output
    assert yaml_path.read_text(encoding="utf-8") == raw_before

    # `mvd tune --apply` writes default-valued keys while keeping comments, ${COMFY_URL}, and 0.70.
    applied = runner.invoke(cli_mod.app, ["tune", "--apply", "-p", str(proj_dir)])
    assert applied.exit_code == 0, applied.output
    updated_text = yaml_path.read_text(encoding="utf-8")
    assert "${COMFY_URL:-http://127.0.0.1:8188}" in updated_text
    assert "# faster-whisper model size" in updated_text

    loaded = load_config(yaml_path)
    assert loaded.prepare.whisper_multilingual is True
    assert loaded.prepare.whisper_model == "large-v3-turbo"
    assert loaded.video.cut_mode == "phrases"
    assert loaded.video.lipsync_min_vocal_fraction == 0.35
    assert loaded.planning.max_lipsync_share == 0.70  # custom value preserved!

    # `mvd tune --apply --force` overrides the custom 0.70 value too.
    forced = runner.invoke(cli_mod.app, ["tune", "--apply", "--force", "-p", str(proj_dir)])
    assert forced.exit_code == 0, forced.output
    assert load_config(yaml_path).planning.max_lipsync_share == 0.35

    # YAML 1.1 reserved word language code 'no' (Norwegian) is safely quoted, not boolean False!
    # Seed legacy default 0.45 so planning.max_lipsync_share -> 0.35 expands `planning: {}`.
    no_profile = TrackProfile(languages=["no"], multilingual=False, drop_or_chop_heavy=True)
    no_cfg = ProjectConfig()
    no_cfg.prepare.whisper_model = "small"
    no_cfg.planning.max_lipsync_share = 0.45
    no_adj = tuning.recommend_adjustments(no_cfg, no_profile, force=True)
    assert any(a.key == "planning.max_lipsync_share" and a.recommended == 0.35 for a in no_adj)
    minimal_yaml = tmp_path / "minimal.yaml"
    minimal_yaml.write_text(
        "prepare:\n  whisper_language:\n  whisper_model: small\n"
        "title: Norsk Sang\n"
        "planning: {}  # empty flow mapping\n",
        encoding="utf-8",
    )
    tuning.apply_adjustments_to_yaml(minimal_yaml, no_adj)
    minimal_text = minimal_yaml.read_text(encoding="utf-8")
    assert "max_lipsync_share:" in minimal_text
    assert minimal_text.count("planning:") == 1
    reloaded = load_config(minimal_yaml)
    assert reloaded.prepare.whisper_language == "no"
    assert reloaded.prepare.whisper_model == "large-v3-turbo"
    assert reloaded.planning.max_lipsync_share == 0.35


def test_legacy_045_max_lipsync_share_keeps_autotune_and_preserves_pop_ballad() -> None:
    """Pre-v2.7 projects saved with legacy template default 0.45 still receive auto-tune."""
    legacy_cfg = ProjectConfig()
    legacy_cfg.planning.max_lipsync_share = 0.45

    def _analysis(tempo_bpm: float, profile: TrackProfile) -> Analysis:
        return Analysis(
            duration=30.0,
            tempo_bpm=tempo_bpm,
            beats=[],
            bars=[],
            bar_intensity=[],
            vocal_windows=[],
            track_profile=profile,
        )

    hiphop_cfg, hiphop_adj = tuning.tune_config_for_planning(
        legacy_cfg,
        _analysis(92.0, TrackProfile(rap_or_fast_vocal=True)),
    )
    assert hiphop_cfg.planning.max_lipsync_share == pytest.approx(0.60)
    assert any(a.key == "planning.max_lipsync_share" and a.applied for a in hiphop_adj)

    inst_cfg, _ = tuning.tune_config_for_planning(
        legacy_cfg,
        _analysis(120.0, TrackProfile(vocal_mode="instrumental")),
    )
    assert inst_cfg.planning.max_lipsync_share == pytest.approx(0.0)

    extreme_cfg, _ = tuning.tune_config_for_planning(
        legacy_cfg,
        _analysis(140.0, TrackProfile(extreme_vocals=True)),
    )
    assert extreme_cfg.planning.max_lipsync_share == pytest.approx(0.30)

    drop_cfg, _ = tuning.tune_config_for_planning(
        legacy_cfg,
        _analysis(128.0, TrackProfile(drop_or_chop_heavy=True)),
    )
    assert drop_cfg.planning.max_lipsync_share == pytest.approx(0.35)

    # Ordinary pop/ballad projects saved at legacy 0.45 are NOT overwritten silently.
    pop_cfg, pop_adj = tuning.tune_config_for_planning(
        legacy_cfg,
        _analysis(82.0, TrackProfile()),
    )
    assert pop_cfg.planning.max_lipsync_share == pytest.approx(0.45)
    assert not any(a.key == "planning.max_lipsync_share" for a in pop_adj)


def test_cli_analyze_with_tune_flag_persists_profile_and_config(project: Project) -> None:
    project.write_text(
        "inputs/style.md",
        "Music style: Bilingual Spanish and English reggaeton EDM drop, 128 BPM\n",
    )
    project.write_text(
        "inputs/lyrics.txt",
        "[Verse 1]\nEn la noche con fuego\n[Chorus]\nRunning through the dark tonight\n[Drop]\n",
    )
    project.write_text("inputs/word_timestamps.json", "[]\n")
    yaml_path = project.root / "project.yaml"
    raw = (
        yaml_path.read_text(encoding="utf-8")
        .replace("word_timestamps: null", "word_timestamps: inputs/word_timestamps.json")
        .replace("max_lipsync_share: null", "max_lipsync_share: 0.45")
    )
    yaml_path.write_text(raw, encoding="utf-8")

    runner = CliRunner()
    res = runner.invoke(cli_mod.app, ["analyze", "--tune", "-p", str(project.root)])
    assert res.exit_code == 0, res.output
    assert "Updated" in res.output
    updated_cfg = load_config(yaml_path)
    assert updated_cfg.prepare.whisper_multilingual is True
    assert updated_cfg.prepare.whisper_model == "large-v3-turbo"
    assert updated_cfg.video.dynamic_pacing is True
    assert updated_cfg.planning.max_lipsync_share == 0.35
    saved_analysis = project.load_analysis()
    assert saved_analysis.track_profile is not None
    assert saved_analysis.track_profile.multilingual is True


def test_yaml_update_avoids_nested_block_corruption_and_english_only_model_conflict(
    tmp_path: Path,
) -> None:
    # 1. Inserting a missing scalar into a section that ends with a nested mapping (or list)
    # must append at the section level rather than inside the nested mapping.
    yaml_with_nested = tmp_path / "nested.yaml"
    yaml_with_nested.write_text(
        "title: Nested Section Test\n"
        "comfy:\n"
        "  base_url: http://127.0.0.1:8188\n"
        "  headers:\n"
        "    Authorization: Bearer token\n"
        "video:\n"
        "  fps: 24\n",
        encoding="utf-8",
    )
    adj_nested = [
        tuning.Adjustment(
            key="comfy.request_timeout",
            current=60.0,
            recommended=45.0,
            reason="shorten timeout",
            applied=True,
        ),
        tuning.Adjustment(
            key="video.dynamic_pacing",
            current=False,
            recommended=True,
            reason="drop pacing",
            applied=True,
        ),
    ]
    tuning.apply_adjustments_to_yaml(yaml_with_nested, adj_nested)
    cfg_nested = load_config(yaml_with_nested)
    assert cfg_nested.comfy.request_timeout == 45.0
    assert cfg_nested.comfy.headers == {"Authorization": "Bearer token"}
    assert cfg_nested.video.dynamic_pacing is True

    # 2. If `prepare.whisper_model` is an English-only `*.en` model in project.yaml and only
    # `prepare.whisper_language` or `prepare.whisper_multilingual` is passed to apply_adjustments,
    # it automatically upgrades `whisper_model` so validation never crashes.
    en_yaml = tmp_path / "en_model.yaml"
    en_yaml.write_text(
        "title: Spanish Track\nprepare:\n  whisper_model: base.en\n",
        encoding="utf-8",
    )
    only_lang_adj = [
        tuning.Adjustment(
            key="prepare.whisper_language",
            current=None,
            recommended="es",
            reason="lock Spanish",
            applied=True,
        )
    ]
    written = tuning.apply_adjustments_to_yaml(en_yaml, only_lang_adj)
    assert {a.key for a in written} == {"prepare.whisper_language", "prepare.whisper_model"}
    cfg_en = load_config(en_yaml)
    assert cfg_en.prepare.whisper_language == "es"
    assert cfg_en.prepare.whisper_model == "large-v3-turbo"


def test_monolingual_non_latin_title_hint_does_not_force_multilingual() -> None:
    # A pure Japanese title with no Latin letters and starter/empty lyrics should be detected
    # as monolingual 'ja', not multilingual.
    langs, multi = tuning.detect_languages(title_hint="真夜中の雨")
    assert langs == ["ja"]
    assert multi is False

    # A mixed English + Korean title with starter/empty lyrics is multilingual.
    langs_bi, multi_bi = tuning.detect_languages(title_hint="Midnight Rain (밤비)")
    assert set(langs_bi) == {"en", "ko"}
    assert multi_bi is True


def test_adversarial_and_stress_inputs_for_track_profiling(tmp_path: Path) -> None:
    # Oversized style/lyrics with YAML injection tokens, bidi control chars, and regex edge cases.
    huge_lyrics = "\n".join(
        [
            f"[Verse {i} – Whispered, 3/4]\n" + ("Je marche dans la nuit avec toi " * 15)
            for i in range(250)
        ]
    )
    adversarial_style = (
        "Dark synthpop, bilingual French and English, -trap, -male vocals, "
        "${AWS_SECRET_ACCESS_KEY}, \u202e[Chorus: Piano]\u202c; # yaml: : { [ ] }"
    )
    profile = tuning.profile_track(
        lyrics_text=huge_lyrics,
        style_text=adversarial_style,
        title_hint="Adversarial: *alias &anchor",
    )
    assert set(profile.languages) == {"en", "fr"}
    assert profile.multilingual is True
    assert profile.beats_per_bar_hint == 3
    assert profile.vocal_mode == "solo"

    # Path traversal in config.inputs.lyrics must be rejected cleanly by Project.path
    proj_dir = tmp_path / "sec_proj"
    api_mod.init_project(proj_dir)
    proj = Project.open(proj_dir)
    proj.config.inputs.lyrics = "../../etc/passwd"
    with pytest.raises(ConfigError):
        tuning.read_optional_project_inputs(proj)


def test_greek_and_indic_language_detection_and_syllable_counting() -> None:
    # Monolingual Greek lyrics and title hint lock whisper_language='el'.
    langs_el, multi_el = tuning.detect_languages(lyrics_text="[Verse 1]\nΑγάπη και μουσική\n")
    assert langs_el == ["el"]
    assert multi_el is False

    langs_el_title, multi_el_title = tuning.detect_languages(title_hint="Αγάπη")
    assert langs_el_title == ["el"]
    assert multi_el_title is False

    # Bilingual Greek + English triggers multilingual mode.
    langs_bi, multi_bi = tuning.detect_languages(
        lyrics_text="[Verse 1]\nΑγάπη μου\n[Chorus]\nRunning through the night with you\n"
    )
    assert set(langs_bi) == {"el", "en"}
    assert multi_bi is True

    # Additional non-Latin scripts (Hebrew, Bengali, Tamil, Georgian) detect cleanly.
    assert tuning.detect_languages(title_hint="שלום")[0] == ["he"]
    assert tuning.detect_languages(title_hint="বাংলা")[0] == ["bn"]
    assert tuning.detect_languages(title_hint="தமிழ்")[0] == ["ta"]
    assert tuning.detect_languages(title_hint="საქართველო")[0] == ["ka"]

    # Greek syllable counting handles monotonic/polytonic accents and diphthongs.
    assert tuning._line_syllables("Αγάπη") == 3
    assert tuning._line_syllables("καλημέρα") == 4
    assert tuning._line_syllables("μουσική") == 3

    # Hindi/Devanagari syllable counting accounts for virama consonant clusters.
    assert tuning._line_syllables("नमस्ते") == 3  # na-mas-te (4 letters - 1 virama)
    assert tuning._line_syllables("प्यार") == 2  # pyaa-r (3 letters - 1 virama)
    assert tuning._line_syllables("ज़िन्दगी") == 3  # zin-da-gi (4 letters - 1 virama)

    # Accented trailing 'é' in Latin is not mistaken for silent English 'e'.
    assert tuning._line_syllables("café") == 2
    assert tuning._line_syllables("time") == 1

    # Language adjectives inside Visual direction or Exclusions must not override musical language.
    style_with_visual_ref = (
        "Music style: Indie folk ballad, warm acoustic guitar\n\n"
        "Visual direction: Singer walks through ancient Greek ruins with a French bulldog.\n\n"
        "Exclusions: Japanese neon signs, Arabic calligraphy\n"
    )
    en_lyrics = "[Verse 1]\nWalking through the night with you and never looking back\n"
    langs_clean, multi_clean = tuning.detect_languages(
        lyrics_text=en_lyrics, style_text=style_with_visual_ref
    )
    assert langs_clean == ["en"]
    assert multi_clean is False


def test_profile_track_recognizes_vocal_group_and_kpop_group_cues() -> None:
    for cue in (
        "K-pop group dance track",
        "Kpop group dance track",
        "Energetic vocal group anthem",
        "Girl group EDM",
    ):
        prof = tuning.profile_track(
            lyrics_text="[Verse 1]\nDancing under neon lights\n",
            style_text=f"Music style: {cue}\n",
        )
        assert prof.vocal_mode == "group", f"Expected group for {cue!r}, got {prof.vocal_mode!r}"


def test_profile_track_ignores_instrumental_quartet_and_solo_call_and_response() -> None:
    jazz_solo = tuning.profile_track(
        lyrics_text="[Verse 1]\nSmoke curling up toward the ceiling\n",
        style_text=(
            "Music style: Nocturnal jazz noir ballad driven by a velvety solo female vocal "
            "performance over a classic acoustic quartet and string ensemble.\n"
        ),
    )
    assert jazz_solo.vocal_mode == "solo"

    # Instrumental ensemble/quartet/trio section headers must not trigger group vocals either.
    for section_hdr in (
        "String Quartet Solo",
        "Jazz Trio Break",
        "Brass Ensemble Interlude",
        "Instrumental: Quartet",
    ):
        inst_break = tuning.profile_track(
            lyrics_text=f"[Verse 1]\nSmoke in the night\n\n[{section_hdr}]\n\n[Chorus]\nStay\n",
            style_text="Music style: Slow jazz ballad with solo female vocal.\n",
        )
        assert inst_break.vocal_mode == "solo", (
            f"Unexpected {inst_break.vocal_mode!r} for {section_hdr!r}"
        )

    for solo_style in (
        "Modern dance pop with confident solo female lead vocal, stacked "
        "self-harmonies, and call-and-response ad-libs in the chorus.",
        "Upbeat pop with solo female singer and call-and-response ad-libs.",
        "Electro-pop with solo singer and call-and-response vocal hooks.",
    ):
        pop_solo = tuning.profile_track(
            lyrics_text="[Verse 1]\nAll systems ready tonight\n",
            style_text=f"Music style: {solo_style}\n",
        )
        assert pop_solo.vocal_mode == "solo", (
            f"Unexpected {pop_solo.vocal_mode!r} for {solo_style!r}"
        )

    # Explicit vocal quartet and duet call-and-response (including both genders) stay group/duet.
    vocal_quartet = tuning.profile_track(
        lyrics_text="[Verse 1]\nHold the harmony\n",
        style_text="Music style: A cappella vocal quartet in close harmony.\n",
    )
    assert vocal_quartet.vocal_mode == "group"

    vocal_ensemble_section = tuning.profile_track(
        lyrics_text="[Verse 1]\nLift it up\n\n[Chorus: Ensemble]\nHigher now\n",
        style_text="Music style: Uplifting pop anthem.\n",
    )
    assert vocal_ensemble_section.vocal_mode == "group"

    duet_cr = tuning.profile_track(
        lyrics_text="[Verse 1]\nWhere did you go\n",
        style_text="Music style: Indie folk with call-and-response male and female vocals.\n",
    )
    assert duet_cr.vocal_mode == "duet"

    duet_both_genders = tuning.profile_track(
        lyrics_text="[Verse 1]\nWhere did you go\n",
        style_text=(
            "Music style: Indie folk with solo female vocal in the verse and "
            "male vocal in a call-and-response chorus.\n"
        ),
    )
    assert duet_both_genders.vocal_mode == "duet"


def test_prose_negative_exclusions_and_digit_tags_do_not_leak() -> None:
    # Prose exclusions ("no trap", "avoid acoustic", "no rap") and digit-leading "-808s"
    # must be stripped before profiling and genre inference, while "no vocals" stays instrumental.
    dance_style = (
        "dance pop anthem, modern EDM-pop, 130 BPM, four-on-the-floor drive, "
        "no rap sections, no slow breakdowns, avoid trap, avoid lo-fi, avoid acoustic, "
        "avoid folk, avoid rock, ‑808s"
    )
    profile = tuning.profile_track(
        lyrics_text="[Verse 1]\nKeep the rhythm steady\n[Chorus]\nHold the pace\n",
        style_text=dance_style,
    )
    assert profile.rap_or_fast_vocal is False
    assert profile.vocal_mode == "solo"

    inst_profile = tuning.profile_track(
        lyrics_text="",
        style_text="Cinematic synthwave, 118 BPM, no vocals, avoid trap",
    )
    assert inst_profile.vocal_mode == "instrumental"
    assert inst_profile.rap_or_fast_vocal is False


def test_vietnamese_french_horn_and_spanglish_language_detection() -> None:
    import unicodedata

    # Vietnamese detected from style cue and from NFC/NFD Vietnamese diacritics.
    vi_style = "High-energy Vietnamese female vocal, 135 BPM, electronic dance-pop"
    vi_lyrics = "[Verse 1]\nPhố lên đèn rồi, em cũng lên đồ thôi\nGió bay ngang đầu\n"
    langs_vi, multi_vi = tuning.detect_languages(lyrics_text=vi_lyrics, style_text=vi_style)
    assert langs_vi == ["vi"]
    assert multi_vi is False

    langs_nfd, _ = tuning.detect_languages(
        lyrics_text=unicodedata.normalize("NFD", "[Verse 1]\nNhịp chạy thành phố\n")
    )
    assert langs_nfd == ["vi"]

    # "French horn" / "English horn" are instruments, not vocal languages.
    zh_style = "90s Mandopop power ballad, grand piano, subtle French horn, subtle English horn"
    zh_lyrics = "[Verse 1]\n你推开门的那一刻\n时间忽然停在半空\n"
    langs_zh, multi_zh = tuning.detect_languages(lyrics_text=zh_lyrics, style_text=zh_style)
    assert langs_zh == ["zh"]
    assert multi_zh is False

    # Everyday Spanglish lyrics trigger bilingual es + en detection.
    spanglish_lyrics = (
        "[Verse 1: Male]\n"
        "Dime tu nombre, sin presión\n"
        "Una pregunta y esta canción\n"
        "Say one real thing, and then we'll see\n"
        "If you're even worth a dance with me\n"
        "[Chorus]\n"
        "Mitad y mitad, tú y yo, vamos a bailar otra vez\n"
        "Every step through the night you never let go\n"
    )
    langs_sp, multi_sp = tuning.detect_languages(
        lyrics_text=spanglish_lyrics,
        style_text="upbeat Latin dance-pop, 122 BPM, piano montuno",
    )
    assert set(langs_sp) == {"en", "es"}
    assert multi_sp is True


def test_standalone_speaker_and_stage_direction_tags_preserve_sections_and_cast() -> None:
    # Standalone [Female]/[Male]/[Both] qualify the active section instead of erasing [Chorus],
    # and stage cues ([Key Change], [Call & Response], [Harmony], [Stop-time], [Snap]) never
    # invent fake singers or overwrite the section.
    duet_lyrics = (
        "[Chorus]\n"
        "[Female]\nFirst line\n"
        "[Key Change]\n"
        "[Male]\nSecond line\n"
        "[Stop-time]\n"
        "[Both]\nThird line\n"
    )
    parsed = lyrics_mod.parse_lyrics(duet_lyrics)
    assert [(ln.section, ln.text) for ln in parsed] == [
        ("Chorus: Female", "First line"),
        ("Chorus: Male", "Second line"),
        ("Chorus: Both", "Third line"),
    ]
    assert all(lyrics_mod.is_hook_section(ln.section) for ln in parsed)
    assert tuning.profile_track(lyrics_text=duet_lyrics).vocal_mode == "duet"

    # Solo track with [Call & Response], [Harmony], [Snap], [A Cappella], [genre: ...] stays solo.
    solo_lyrics = (
        "[Verse 1]\n[genre: edm dance pop]\n[Snap]\nWalking through the night\n"
        "[Chorus]\n[Call & Response]\nLet it go\n[Harmony]\n(Let it go)\n"
        "[A Cappella]\nStill standing\n[Vocals: Rapid, Staccato]\nKeep moving\n"
    )
    solo_parsed = lyrics_mod.parse_lyrics(solo_lyrics)
    assert [ln.section for ln in solo_parsed] == [
        "Verse 1",
        "Chorus",
        "Chorus",
        "Chorus",
        "Chorus",
    ]
    assert tuning.profile_track(lyrics_text=solo_lyrics).vocal_mode == "solo"

    # Named members after a role dash unwrap to distinct singers; mood dashes keep the role.
    assert lyrics_mod.section_singers("Female - LINA") == {"lina"}
    assert lyrics_mod.section_singers("Verse 1: Female - JAE") == {"jae"}
    assert lyrics_mod.section_singers("Both - JAE & MISO") == {"jae", "miso"}
    assert lyrics_mod.section_singers("Both - Quiet") is None
    assert lyrics_mod.section_singers("Female - veiled, sustained") == {"female"}
    assert lyrics_mod.section_singers("Deep Male Hype") == {"male"}
    assert lyrics_mod.section_singers("Female Laugh") == set()

    group_lyrics = (
        "[Verse 1]\n[Female - LINA]\nLine 1\n[Female - JAE]\nLine 2\n"
        "[Chorus]\n[Female - MISO]\nLine 3\n[Both - JAE & MISO]\nLine 4\n"
    )
    group_parsed = lyrics_mod.parse_lyrics(group_lyrics)
    assert [ln.section for ln in group_parsed] == [
        "Verse 1: Female - LINA",
        "Verse 1: Female - JAE",
        "Chorus: Female - MISO",
        "Chorus: Both - JAE & MISO",
    ]
    assert tuning.profile_track(lyrics_text=group_lyrics).vocal_mode == "group"

    # Salsa sections [Mambo] and [Soneo] open structural sections without inventing a 3rd singer.
    salsa_lyrics = "[Verse 1: Voice A]\nLine 1\n[Mambo]\n[Soneo: Voice B]\nLine 2\n"
    assert tuning.profile_track(lyrics_text=salsa_lyrics).vocal_mode == "duet"


@pytest.mark.parametrize(
    ("cue", "expected"),
    [
        ("Female - Breathy", {"female"}),
        ("Male - Powerful", {"male"}),
        ("Verse 1: Female - Whispered", {"female"}),
        ("Chorus: Male - Raspy", {"male"}),
        ("Female - Soulful Belting", {"female"}),
        ("Female - LINA", {"lina"}),
    ],
)
def test_role_dash_keeps_role_for_capitalized_delivery_notes(cue: str, expected: set[str]) -> None:
    # Suno writes "[Chorus: Male - Powerful]"; a capitalized delivery adjective is not a singer.
    assert lyrics_mod.section_singers(cue) == expected


def test_capitalized_delivery_notes_keep_a_solo_track_solo() -> None:
    lyrics = "[Verse 1: Female - Breathy]\nline a\n[Chorus: Female - Powerful]\nline b\n"
    assert tuning.profile_track(lyrics_text=lyrics).vocal_mode == "solo"


def test_yoruba_igbo_and_portuguese_lyrics_avoid_false_language_hits() -> None:
    # Yoruba/Igbo dot-below vowels (ẹ ọ ị ụ) are shared with Vietnamese and must not mean "vi".
    yoruba = "[Verse 1]\nỌmọ mi, ẹ jẹ ka jo\nỌlọrun ṣe é fún wa\n"
    assert "vi" not in tuning.detect_languages(lyrics_text=yoruba)[0]
    igbo = "[Verse 1]\nObi m ụtọ, ị bụ onye m\n"
    assert "vi" not in tuning.detect_languages(lyrics_text=igbo)[0]
    # Portuguese "vamos" / "vez" are shared with Spanish and must not add "es".
    portuguese = (
        "[Verse 1]\nVamos dançar mais uma vez\nNão sei por que você\n"
        "Toda vez que a noite vem\nVamos juntos outra vez\n"
    )
    assert "es" not in tuning.detect_languages(lyrics_text=portuguese)[0]


def test_no_vocal_chops_is_stripped_but_no_vocals_is_kept() -> None:
    stripped = tuning.strip_negative_style_tags("edm, no vocal chops, female vocals")
    assert "vocal chops" not in stripped
    assert "female vocals" in stripped
    assert "no vocals at all" in tuning.strip_negative_style_tags("ambient, no vocals at all")


# --- Director guidance is visual direction: analysis must not read it -------------------------

_COMPOSED = (
    "# Music Style\nindie folk ballad\n\n"
    "# Director Guidance\nrap battle on a 6/8 groove\n\n"
    "Never show: logos\n"
)


def test_musical_style_portion_stops_at_director_guidance() -> None:
    portion = tuning._musical_style_portion(_COMPOSED)
    assert "indie folk ballad" in portion
    assert "rap battle" not in portion
    assert "6/8" not in portion


def test_musical_style_portion_empty_when_only_guidance_is_written() -> None:
    assert tuning.musical_style_text("# Director Guidance\nrap battle\n").strip() == ""


def test_musical_style_portion_stops_at_style_reference_images() -> None:
    text = "# Music Style\nlo-fi\n\n# Style Reference Images\nneon rap cyberpunk\n"
    assert "neon" not in tuning.musical_style_text(text)
    assert "lo-fi" in tuning.musical_style_text(text)


def test_guidance_heading_variants_are_recognized() -> None:
    for heading in (
        "## Director Guidance",
        "#director_guidance",
        "# DIRECTOR   GUIDANCE",
        "# Director Guidance:",
        "## Director Guidance ##",
        "### Style Reference Image:",
    ):
        text = f"# Music Style\nfolk\n\n{heading}\nrap\n"
        assert "rap" not in tuning.musical_style_text(text), heading


def test_guidance_heading_does_not_match_across_newlines() -> None:
    text = "# Music Style\nfolk\n\n#\ndirector\nguidance\nindie rock\n"
    portion = tuning.musical_style_text(text)
    assert "indie rock" in portion


def test_guidance_heading_handles_crlf_line_endings() -> None:
    text = "# Music Style\r\nfolk\r\n\r\n# Director Guidance\r\nrap battle\r\n"
    portion = tuning.musical_style_text(text)
    assert "folk" in portion
    assert "rap" not in portion


def test_profile_ignores_guidance_but_not_music_style() -> None:
    base = tuning.profile_track(style_text="# Music Style\nindie folk ballad\n")
    with_guidance = tuning.profile_track(
        style_text=(
            "# Music Style\nindie folk ballad\n\n# Director Guidance\nrap battle, fast flow\n"
        )
    )
    assert with_guidance.rap_or_fast_vocal == base.rap_or_fast_vocal
    assert with_guidance.reasons == base.reasons

    rap_style = tuning.profile_track(style_text="# Music Style\nfast flow rap\n")
    assert rap_style.rap_or_fast_vocal is True


def test_prepare_written_style_without_headings_is_unchanged() -> None:
    text = "Music style: dream pop, 96 BPM\n\nVisual direction: rain-soaked streets\n"
    assert tuning.musical_style_text(text) == "Music style: dream pop, 96 BPM"


def test_capability_flag_is_exported() -> None:
    assert tuning.ANALYSIS_IGNORES_DIRECTOR_GUIDANCE is True


@pytest.mark.parametrize(
    ("style_text", "lyrics_text"),
    [
        ("Dark synth-pop, growling synth bass, punchy kick, smooth female vocals", ""),
        ("Trap anthem with growling 808 and crisp hi-hats", ""),
        ("Cyberpunk groove, growling, heavily saturated analog reese", ""),
        ("Classic rock ballad with screaming guitar solo in the outro", ""),
        ("Acid electro track with screaming 303 lead and bright pads", ""),
        ("Chamber crossover with screaming violin and cello ostinato", ""),
        ("The bass growls underneath while guitars scream over the chorus.", ""),
        ("Nu-disco groove with growling chorus bass and warm Rhodes", ""),
        ("Industrial dance with distorted guitars and harsh analog synths", ""),
        ("Lo-fi jazz with whispered hi-hats and brushed snare", ""),
        ("Retro synthwave with robotic synth arpeggio and gated snare", ""),
        ("Growling synth bass and clean female vocals", ""),
        ("Clean female vocals over growling synth bass", ""),
        ("Screaming guitar solo with smooth male vocals", ""),
        ("Distorted guitars & soaring vocals", ""),
        ("Growling 808 + angelic singing", ""),
        ("Clean vocals with distorted guitars", ""),
        ("Growling synth bass / clean female vocals", ""),
        ("Growling synth bass feat. clean female vocals", ""),
        ("Instrumentation: growling synth bass — smooth female vocals", ""),
        ("Dark synthwave – growling synth bass – clean female vocals", ""),
        ("8-voice growling synth with clean melody", ""),
        ("Multi-voice distorted synth pad", ""),
        ("Single growling bass pulse", ""),
        ("Growling chord voicing and warm Rhodes", ""),
        ("Whispered hi-hats and belted vocals", ""),
        (
            "Melodic pop with clean vocals",
            "[Intro – growling synth bass]\nLa la la\n[Solo – screaming guitar]\n",
        ),
        ("Dark metalcore, screamed vocals, instrumental only", ""),
        ("Clean indie pop, -screamed vocals, avoid vocoder, no harsh vocals", ""),
    ],
)
def test_zero_dictionary_text_fallback_ignores_instrumental_descriptors(
    style_text: str, lyrics_text: str
) -> None:
    profile = tuning.profile_track(lyrics_text=lyrics_text, style_text=style_text)
    assert profile.extreme_vocals is False
    assert profile.harsh_vocals is False
    assert profile.whispered_vocals is False


@pytest.mark.parametrize(
    ("style_text", "lyrics_text", "expect_harsh", "expect_whisper", "expect_extreme"),
    [
        ("Aggressive track with screamed vocals and pounding drums", "", True, False, True),
        ("Dark groove with growled lead vocals", "", True, False, True),
        ("Alt rock where the vocalist screams in the bridge", "", True, False, True),
        ("Melodic metalcore, 140 BPM", "", True, False, True),
        ("Technical death metal with blast beats", "", True, False, True),
        ("Death growl over heavy drop-tuned riffs", "", True, False, True),
        ("Fry scream over dark atmospheric guitars", "", True, False, True),
        ("Post-hardcore anthem with screaming chorus", "", True, False, True),
        ("Lo-fi punk with distorted vocals", "", True, False, True),
        ("Industrial track with harsh vocals", "", True, False, True),
        ("Alt rock", "[Chorus: screamed]\nBreak the walls down\n", True, False, True),
        ("Alt rock", "[Screamed]\nBreak the walls down\n", True, False, True),
        ("Alt rock", "[Verse 1]\n[Screamed] Break the walls down\n", True, False, True),
        ("Alt rock", "[Chorus: distorted]\nStatic in the air\n", True, False, True),
        ("Alt rock", "[Chorus: distorted, raw vocals]\nStatic in the air\n", True, False, True),
        ("Alt rock", "[Chorus: screamed and whispered]\nPush and pull\n", True, True, True),
        ("Dream pop with whispered vocals", "", False, True, True),
        ("Dream pop with whispered voice", "", False, True, True),
        ("Industrial rock with harsh female voice", "", True, False, True),
        ("Garage punk with distorted voice", "", True, False, True),
        ("Electro track with robotic voice", "", False, False, True),
        ("Indie pop", "[Intro]\n[Whispered] Stay quiet now\n", False, True, True),
        ("Dream pop with whispered and breathy vocals", "", False, True, True),
        ("Dream pop with whispered / breathy vocals", "", False, True, True),
        ("Post-hardcore with screamed and clean vocals", "", True, False, True),
        ("Post-hardcore with screamed / clean vocals", "", True, False, True),
        ("Atmospheric ballad, whispered intro with soft strings", "", False, True, True),
        ("Indie pop", "[Bridge: almost whispered]\nStay quiet now\n", False, True, True),
        ("Electro-funk with vocoder melodies", "", False, False, True),
        ("Synth-pop with robotic vocals", "", False, False, True),
    ],
)
def test_zero_dictionary_text_fallback_classifies_vocal_delivery_cleanly(
    style_text: str,
    lyrics_text: str,
    expect_harsh: bool,
    expect_whisper: bool,
    expect_extreme: bool,
) -> None:
    profile = tuning.profile_track(lyrics_text=lyrics_text, style_text=style_text)
    assert profile.harsh_vocals is expect_harsh
    assert profile.whispered_vocals is expect_whisper
    assert profile.extreme_vocals is expect_extreme


def _synth_clean_vocal_wave(
    dur_sec: float, sr: int, *, amp: float = 0.25, f0: float = 240.0
) -> np.ndarray:
    t = np.arange(int(dur_sec * sr), dtype=np.float64) / float(sr)
    sig = (
        amp * np.sin(2.0 * np.pi * f0 * t)
        + 0.45 * amp * np.sin(2.0 * np.pi * 2.0 * f0 * t)
        + 0.20 * amp * np.sin(2.0 * np.pi * 3.0 * f0 * t)
    )
    return np.column_stack([sig, sig]).astype(np.float32)


def _synth_scream_wave(dur_sec: float, sr: int, *, seed: int = 11, amp: float = 0.5) -> np.ndarray:
    rng = np.random.default_rng(seed)
    noise = amp * rng.standard_normal(int(dur_sec * sr))
    return np.column_stack([noise, noise]).astype(np.float32)


def _synth_whisper_wave(dur_sec: float, sr: int, *, seed: int = 19) -> np.ndarray:
    from scipy import signal

    rng = np.random.default_rng(seed)
    n = int(dur_sec * sr)
    raw = rng.standard_normal(n)
    sos = signal.butter(4, [2200.0, 6200.0], btype="bandpass", fs=sr, output="sos")
    airy = signal.sosfiltfilt(sos, raw)
    airy = airy / max(float(np.sqrt(np.mean(airy * airy))), 1e-9) * 0.035  # ~ -29 dBFS
    return np.column_stack([airy, airy]).astype(np.float32)


def test_audio_first_clean_vocals_override_prose_and_noisy_instrumental_stems() -> None:
    from mvdirector.audio.stem_autopsy import analyze_stem_autopsy

    sr = 22050
    dur = 12.0
    voc = _synth_clean_vocal_wave(dur, sr, amp=0.35, f0=260.0)
    # Noisy growling bass/synth in the bass stem at lower level so vocals dominate clean mask.
    bass = _synth_scream_wave(dur, sr, seed=3, amp=0.10)
    report = analyze_stem_autopsy({"vocals": voc, "bass": bass}, sr=sr, use_ml=False)
    analysis = Analysis(
        duration=dur,
        tempo_bpm=120.0,
        beats=[0.5 * i for i in range(24)],
        bars=[2.0 * i for i in range(6)],
        bar_intensity=[0.7] * 6,
        vocal_windows=[TimeSpan(start=0.0, end=dur)],
        stem_autopsy=report,
    )
    # Even if prose falsely mentions harsh/screamed cues, measured clean vocal audio wins.
    profile = tuning.profile_track(
        style_text="Growling synth bass, screaming guitar solo, screamed vocals",
        lyrics_text="[Chorus: screamed]\nClean melody line\n",
        analysis=analysis,
    )
    assert profile.harsh_vocals is False
    assert profile.whispered_vocals is False
    assert profile.extreme_vocals is False


def test_audio_first_detects_harsh_screamed_vocals_with_no_style_text() -> None:
    from mvdirector.audio import genre as genre_mod
    from mvdirector.audio.stem_autopsy import analyze_stem_autopsy
    from mvdirector.models import HARSH_DELIVERY_CUE

    sr = 22050
    dur = 10.0
    scream = _synth_scream_wave(dur, sr, seed=42, amp=0.5)
    report = analyze_stem_autopsy({"vocals": scream}, sr=sr, use_ml=False)
    assert any(
        e.type == "vocal_delivery_regime" and e.director_cue == HARSH_DELIVERY_CUE
        for e in report.events
    )
    analysis = Analysis(
        duration=dur,
        tempo_bpm=136.0,
        beats=[0.44 * i for i in range(22)],
        bars=[1.76 * i for i in range(5)],
        bar_intensity=[0.9] * 5,
        vocal_windows=[TimeSpan(start=0.0, end=dur)],
        stem_autopsy=report,
    )
    # Works with empty style.md and non-English / empty lyrics (language-agnostic).
    profile = tuning.profile_track(style_text="", lyrics_text="", analysis=analysis)
    assert profile.harsh_vocals is True
    assert profile.whispered_vocals is False
    assert profile.extreme_vocals is True

    inferred = genre_mod.infer_genre(style_text="", tempo_bpm=136.0, profile=profile)
    assert inferred.genre == "rock"


def test_audio_first_whispered_track_does_not_trigger_rock_genre() -> None:
    from mvdirector.audio import genre as genre_mod
    from mvdirector.audio.stem_autopsy import analyze_stem_autopsy

    sr = 22050
    dur = 10.0
    whisper = _synth_whisper_wave(dur, sr, seed=29)
    report = analyze_stem_autopsy({"vocals": whisper}, sr=sr, use_ml=False)
    analysis = Analysis(
        duration=dur,
        tempo_bpm=118.0,
        beats=[0.5 * i for i in range(20)],
        bars=[2.0 * i for i in range(5)],
        bar_intensity=[0.4] * 5,
        vocal_windows=[TimeSpan(start=0.0, end=dur)],
        stem_autopsy=report,
    )
    profile = tuning.profile_track(style_text="", lyrics_text="", analysis=analysis)
    assert profile.whispered_vocals is True
    assert profile.harsh_vocals is False
    assert profile.extreme_vocals is True

    inferred = genre_mod.infer_genre(style_text="", tempo_bpm=118.0, profile=profile)
    assert inferred.genre != "rock"


def test_mixed_delivery_gates_aperiodic_spans_without_blanket_capping_clean_chorus() -> None:
    from mvdirector.audio.stem_autopsy import analyze_stem_autopsy
    from mvdirector.config import VideoConfig
    from mvdirector.planning.segmenter import segment

    sr = 22050
    # 4s whispered intro + 2s silence + 14s clean sung chorus (20s total, 22% whispered).
    whisper_intro = _synth_whisper_wave(4.0, sr, seed=5)
    gap = np.zeros((int(2.0 * sr), 2), dtype=np.float32)
    clean_chorus = _synth_clean_vocal_wave(14.0, sr, amp=0.35, f0=290.0)
    voc = np.vstack([whisper_intro, gap, clean_chorus])
    dur = voc.shape[0] / float(sr)

    report = analyze_stem_autopsy({"vocals": voc}, sr=sr, use_ml=False)
    bars = [2.0 * i for i in range(10)]
    beats = [0.5 * i for i in range(40)]
    analysis = Analysis(
        duration=dur,
        tempo_bpm=120.0,
        beats=beats,
        bars=bars,
        bar_intensity=[0.4, 0.4, 0.3, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8],
        vocal_windows=[TimeSpan(start=0.0, end=4.0), TimeSpan(start=6.0, end=20.0)],
        stem_autopsy=report,
    )

    profile = tuning.profile_track(
        lyrics_text="[Intro – whispered]\nSoft line\n[Chorus]\nClean singing line\n",
        analysis=analysis,
    )
    # Short whispered intro (<35% of vocal audio) does NOT trigger a track-wide 0.30 cap.
    assert profile.extreme_vocals is False
    assert profile.whispered_vocals is False
    assert profile.harsh_vocals is False

    # Per-span gating still routes the whispered intro to PERFORMANCE while keeping chorus LIPSYNC.
    segs = segment(
        analysis, VideoConfig(cut_mode="bars", min_clip_seconds=3.5, max_clip_seconds=5.0)
    )
    intro_segs = [s for s in segs if s.end <= 4.5]
    chorus_segs = [s for s in segs if s.start >= 6.0]
    assert intro_segs and all(s.type is ShotType.PERFORMANCE for s in intro_segs)
    assert chorus_segs and all(s.type is ShotType.LIPSYNC for s in chorus_segs)


def test_predominantly_harsh_track_retains_lipsync_candidates_under_budget_cap() -> None:
    from mvdirector.config import VideoConfig
    from mvdirector.models import HARSH_DELIVERY_CUE, StemAutopsyEvent, StemAutopsyReport
    from mvdirector.planning.segmenter import segment

    # 100% screamed track: segmenter must NOT collapse lip-sync to 0 shots; max_lipsync_share=0.30
    # handles budgeting cleanly.
    report = StemAutopsyReport(
        stem_active_spans={
            "vocals": [TimeSpan(start=0.0, end=16.0)],
            "drums": [],
            "bass": [],
            "harmony_fx": [],
        },
        events=[
            StemAutopsyEvent(
                event_id="evt_harsh_1",
                stem="vocals",
                type="vocal_delivery_regime",
                audio_start_sec=0.0,
                audio_end_sec=16.0,
                visual_trigger_sec=0.0,
                director_cue=HARSH_DELIVERY_CUE,
                layer="performance_and_framing",
                priority="high",
            )
        ],
    )
    analysis = Analysis(
        duration=16.0,
        tempo_bpm=120.0,
        beats=[0.5 * i for i in range(32)],
        bars=[2.0 * i for i in range(8)],
        bar_intensity=[0.9] * 8,
        vocal_windows=[TimeSpan(start=0.0, end=16.0)],
        stem_autopsy=report,
    )
    profile = tuning.profile_track(analysis=analysis)
    assert profile.harsh_vocals is True
    assert profile.extreme_vocals is True
    segs = segment(
        analysis, VideoConfig(cut_mode="bars", min_clip_seconds=3.5, max_clip_seconds=5.0)
    )
    assert any(s.type is ShotType.LIPSYNC for s in segs)


def test_vocoder_cue_persists_with_clean_audio_without_marking_harsh() -> None:
    from mvdirector.models import StemAutopsyReport

    report = StemAutopsyReport(
        stem_active_spans={
            "vocals": [TimeSpan(start=1.0, end=12.0)],
            "drums": [],
            "bass": [],
            "harmony_fx": [],
        },
        events=[],
    )
    analysis = Analysis(
        duration=12.0,
        tempo_bpm=124.0,
        beats=[0.5 * i for i in range(24)],
        bars=[2.0 * i for i in range(6)],
        bar_intensity=[0.7] * 6,
        vocal_windows=[TimeSpan(start=1.0, end=12.0)],
        stem_autopsy=report,
    )
    profile = tuning.profile_track(
        style_text="French electro-pop with vocoder melodies",
        analysis=analysis,
    )
    assert profile.extreme_vocals is True
    assert profile.harsh_vocals is False
    assert profile.whispered_vocals is False


def test_clean_rhythmic_rap_vocals_do_not_false_trigger_harsh_delivery() -> None:
    from mvdirector.audio.stem_autopsy import analyze_stem_autopsy
    from mvdirector.models import HARSH_DELIVERY_CUE

    sr = 22050
    rng = np.random.default_rng(77)
    chunks: list[np.ndarray] = []
    # Alternating 180ms voiced rhythmic syllables + 45ms unvoiced consonant bursts (~4.4 syl/s).
    for _ in range(36):
        chunks.append(_synth_clean_vocal_wave(0.18, sr, amp=0.30, f0=155.0))
        burst = (0.08 * rng.standard_normal(int(0.045 * sr))).astype(np.float32)
        chunks.append(np.column_stack([burst, burst]))
    rap_voc = np.vstack(chunks)
    report = analyze_stem_autopsy({"vocals": rap_voc}, sr=sr, use_ml=False)
    harsh_events = [
        e
        for e in report.events
        if e.type == "vocal_delivery_regime" and e.director_cue == HARSH_DELIVERY_CUE
    ]
    assert harsh_events == []


def test_planner_vocal_dynamics_does_not_classify_harsh_scream_as_whisper() -> None:
    from mvdirector.models import (
        HARSH_DELIVERY_CUE,
        AudioSlice,
        Shot,
        StemAutopsyEvent,
        StemAutopsyReport,
    )
    from mvdirector.planning import planner as planner_mod

    report = StemAutopsyReport(
        stem_active_spans={
            "vocals": [TimeSpan(start=0.0, end=8.0)],
            "drums": [],
            "bass": [],
            "harmony_fx": [],
        },
        events=[
            StemAutopsyEvent(
                event_id="evt_harsh_1",
                stem="vocals",
                type="vocal_delivery_regime",
                audio_start_sec=0.0,
                audio_end_sec=8.0,
                visual_trigger_sec=0.0,
                director_cue=HARSH_DELIVERY_CUE,
                layer="performance_and_framing",
                priority="high",
                metrics={"hnr_db": 1.1, "rms_rel_median_db": 0.0},
            )
        ],
    )
    analysis = Analysis(
        duration=8.0,
        tempo_bpm=140.0,
        beats=[0.5 * i for i in range(16)],
        bars=[2.0 * i for i in range(4)],
        bar_intensity=[0.95] * 4,
        vocal_windows=[TimeSpan(start=0.0, end=8.0)],
        stem_autopsy=report,
    )
    shot = Shot(
        id="s001",
        index=0,
        start=0.0,
        end=4.0,
        num_frames=97,
        type=ShotType.LIPSYNC,
        audio_slice=AudioSlice(
            path="assets/audio_slices/s001.wav", start=0.0, end=4.0, head_handle=0.0
        ),
        lyrics="Breaking through the noise",
        intensity=0.95,
    )
    bundle = planner_mod._collect_shot_musical_cues(shot, analysis)
    assert bundle.vocal_dynamics is not None
    assert bundle.vocal_dynamics.delivery_regime == "belt"


def test_segmenter_aperiodic_gating_intersects_vocal_windows_and_avoids_starvation() -> None:
    from mvdirector.models import WHISPER_DELIVERY_CUE, StemAutopsyEvent, StemAutopsyReport
    from mvdirector.planning.segmenter import _is_sung_span

    # 1. Aperiodic span [0.0, 3.0] extends outside vocal_window [2.5, 4.0]: only 0.5s of the
    #    1.5s sung window (33% < 60%) is aperiodic, so the shot stays eligible for lip-sync.
    report = StemAutopsyReport(
        stem_active_spans={
            "vocals": [TimeSpan(start=0.0, end=20.0)],
            "drums": [],
            "bass": [],
            "harmony_fx": [],
        },
        events=[
            StemAutopsyEvent(
                event_id="evt_w_partial",
                stem="vocals",
                type="vocal_delivery_regime",
                audio_start_sec=0.0,
                audio_end_sec=3.0,
                visual_trigger_sec=0.0,
                director_cue=WHISPER_DELIVERY_CUE,
                layer="performance_and_framing",
                priority="medium",
            )
        ],
    )
    analysis = Analysis(
        duration=20.0,
        tempo_bpm=120.0,
        beats=[0.5 * i for i in range(40)],
        bars=[2.0 * i for i in range(10)],
        bar_intensity=[0.7] * 10,
        vocal_windows=[TimeSpan(start=2.5, end=4.0), TimeSpan(start=6.0, end=20.0)],
        stem_autopsy=report,
    )
    assert _is_sung_span(analysis, 0.0, 4.0, 0.25, []) is True

    # 2. Starvation guard: even if stem_active_spans["vocals"] is wide (20s), if 100% of
    #    Whisper-refined vocal_windows ([0.0, 3.0]) is aperiodic, gating does NOT wipe out all
    #    lip-sync shots.
    starvation_analysis = analysis.model_copy(
        update={"vocal_windows": [TimeSpan(start=0.0, end=3.0)]}
    )
    assert _is_sung_span(starvation_analysis, 0.0, 3.0, 0.25, []) is True


@pytest.mark.parametrize("pause_ms", [180, 240, 280, 320])
def test_breath_paused_screamed_vocals_preserve_harsh_regime_and_duration(pause_ms: int) -> None:
    from mvdirector.audio.stem_autopsy import analyze_stem_autopsy
    from mvdirector.models import HARSH_DELIVERY_CUE, WHISPER_DELIVERY_CUE

    sr = 22050
    pause = np.zeros((int(round(pause_ms / 1000.0 * sr)), 2), dtype=np.float32)
    chunks: list[np.ndarray] = []
    for idx in range(6):
        chunks.append(_synth_scream_wave(2.0, sr, seed=100 + idx, amp=0.5))
        if idx < 5:
            chunks.append(pause)
    voc = np.vstack(chunks)
    dur = voc.shape[0] / float(sr)

    report = analyze_stem_autopsy({"vocals": voc}, sr=sr, use_ml=False)
    harsh_events = [
        e
        for e in report.events
        if e.type == "vocal_delivery_regime" and e.director_cue == HARSH_DELIVERY_CUE
    ]
    whisper_events = [
        e
        for e in report.events
        if e.type == "vocal_delivery_regime" and e.director_cue == WHISPER_DELIVERY_CUE
    ]
    assert whisper_events == []
    assert harsh_events
    harsh_spans, _ = report.aperiodic_vocal_spans()
    total_harsh = sum(sp.duration for sp in harsh_spans)
    assert total_harsh >= 10.5, f"Lost harsh duration at {pause_ms}ms pause: {total_harsh:.2f}s"

    analysis = Analysis(
        duration=dur,
        tempo_bpm=140.0,
        beats=[0.5 * i for i in range(int(dur * 2))],
        bars=[2.0 * i for i in range(int(dur // 2))],
        bar_intensity=[0.9] * int(dur // 2),
        vocal_windows=[TimeSpan(start=0.0, end=dur)],
        stem_autopsy=report,
    )
    profile = tuning.profile_track(analysis=analysis)
    assert profile.harsh_vocals is True
    assert profile.whispered_vocals is False
    assert profile.extreme_vocals is True


def test_dynamic_whispered_ballad_never_leaks_into_harsh_or_rock() -> None:
    from scipy import signal

    from mvdirector.audio import genre as genre_mod
    from mvdirector.audio.stem_autopsy import analyze_stem_autopsy
    from mvdirector.models import HARSH_DELIVERY_CUE

    sr = 22050
    rng = np.random.default_rng(31)
    sos = signal.butter(4, [2200.0, 6200.0], btype="bandpass", fs=sr, output="sos")

    def _whisper_at(dur_s: float, target_rms: float) -> np.ndarray:
        raw = signal.sosfiltfilt(sos, rng.standard_normal(int(dur_s * sr)))
        scaled = raw / max(float(np.sqrt(np.mean(raw * raw))), 1e-9) * target_rms
        return np.column_stack([scaled, scaled]).astype(np.float32)

    # -28 dBFS whispered verses + 1s gap + -18 dBFS louder whispered chorus.
    verse = _whisper_at(6.0, 0.04)
    gap = np.zeros((sr, 2), dtype=np.float32)
    chorus = _whisper_at(5.0, 0.125)
    voc = np.vstack([verse, gap, chorus])
    dur = voc.shape[0] / float(sr)

    report = analyze_stem_autopsy({"vocals": voc}, sr=sr, use_ml=False)
    harsh_events = [
        e
        for e in report.events
        if e.type == "vocal_delivery_regime" and e.director_cue == HARSH_DELIVERY_CUE
    ]
    assert harsh_events == []

    analysis = Analysis(
        duration=dur,
        tempo_bpm=88.0,
        beats=[0.68 * i for i in range(16)],
        bars=[2.72 * i for i in range(4)],
        bar_intensity=[0.3, 0.3, 0.5, 0.5],
        vocal_windows=[TimeSpan(start=0.0, end=6.0), TimeSpan(start=7.0, end=dur)],
        stem_autopsy=report,
    )
    profile = tuning.profile_track(analysis=analysis)
    assert profile.harsh_vocals is False
    assert genre_mod.infer_genre(style_text="", tempo_bpm=88.0, profile=profile).genre != "rock"


def test_low_register_guttural_growl_detected_as_harsh() -> None:
    from scipy import signal

    from mvdirector.audio.stem_autopsy import analyze_stem_autopsy
    from mvdirector.models import HARSH_DELIVERY_CUE

    sr = 22050
    rng = np.random.default_rng(55)
    dur = 8.0
    raw = rng.standard_normal(int(dur * sr))
    sos = signal.butter(4, [120.0, 750.0], btype="bandpass", fs=sr, output="sos")
    low_growl = signal.sosfiltfilt(sos, raw)
    low_growl = low_growl / max(float(np.sqrt(np.mean(low_growl * low_growl))), 1e-9) * 0.45
    voc = np.column_stack([low_growl, low_growl]).astype(np.float32)

    report = analyze_stem_autopsy({"vocals": voc}, sr=sr, use_ml=False)
    assert any(
        e.type == "vocal_delivery_regime" and e.director_cue == HARSH_DELIVERY_CUE
        for e in report.events
    )
    analysis = Analysis(
        duration=dur,
        tempo_bpm=130.0,
        beats=[0.5 * i for i in range(16)],
        bars=[2.0 * i for i in range(4)],
        bar_intensity=[0.9] * 4,
        vocal_windows=[TimeSpan(start=0.0, end=dur)],
        stem_autopsy=report,
    )
    profile = tuning.profile_track(analysis=analysis)
    assert profile.harsh_vocals is True
    assert profile.extreme_vocals is True


def test_full_mix_without_vocal_stem_falls_back_to_zero_dictionary_text() -> None:
    from mvdirector.audio.stem_autopsy import analyze_stem_autopsy

    sr = 22050
    dur = 8.0
    mix = _synth_clean_vocal_wave(dur, sr, amp=0.30, f0=220.0)
    # Full-mix autopsy with use_ml=False zero-fills the missing vocals stem.
    report = analyze_stem_autopsy(None, master_audio=mix, sr=sr, use_ml=False)
    assert report.stem_active_spans.get("vocals") == []

    analysis = Analysis(
        duration=dur,
        tempo_bpm=130.0,
        beats=[0.5 * i for i in range(16)],
        bars=[2.0 * i for i in range(4)],
        bar_intensity=[0.8] * 4,
        vocal_windows=[TimeSpan(start=0.5, end=7.5)],
        lyric_lines=[
            LyricLine(text="Break through the walls", section="Chorus", start=1.0, end=6.0)
        ],
        stem_autopsy=report,
    )
    metal = tuning.profile_track(
        style_text="Aggressive metalcore with screamed vocals",
        lyrics_text="[Chorus: screamed]\nBreak through the walls\n",
        analysis=analysis,
    )
    assert metal.harsh_vocals is True
    assert metal.extreme_vocals is True

    pop = tuning.profile_track(
        style_text="Electro-pop, growling synth bass and clean vocals",
        lyrics_text="[Chorus]\nShining in the rain\n",
        analysis=analysis,
    )
    assert pop.harsh_vocals is False
    assert pop.extreme_vocals is False


@pytest.mark.parametrize("leading_mode", ["whisper", "scream"])
def test_seamless_transition_detects_leading_aperiodic_span_and_gates_per_shot(
    leading_mode: str,
) -> None:
    from mvdirector.audio.stem_autopsy import analyze_stem_autopsy
    from mvdirector.config import VideoConfig
    from mvdirector.planning.segmenter import segment

    sr = 22050
    lead = (
        _synth_whisper_wave(4.0, sr, seed=7)
        if leading_mode == "whisper"
        else _synth_scream_wave(4.0, sr, seed=8, amp=0.5)
    )
    # 150ms gap (< 200ms max_gap=20 bridge) into 12s clean sung chorus.
    tiny_gap = np.zeros((int(0.15 * sr), 2), dtype=np.float32)
    chorus = _synth_clean_vocal_wave(12.0, sr, amp=0.35, f0=310.0)
    voc = np.vstack([lead, tiny_gap, chorus])
    dur = voc.shape[0] / float(sr)

    report = analyze_stem_autopsy({"vocals": voc}, sr=sr, use_ml=False)
    harsh_spans, whisper_spans = report.aperiodic_vocal_spans()
    if leading_mode == "whisper":
        assert whisper_spans and whisper_spans[0].duration >= 3.0
    else:
        assert harsh_spans and harsh_spans[0].duration >= 3.0

    bars = [2.0 * i for i in range(8)]
    beats = [0.5 * i for i in range(32)]
    analysis = Analysis(
        duration=dur,
        tempo_bpm=120.0,
        beats=beats,
        bars=bars,
        bar_intensity=[0.6] * 8,
        vocal_windows=[TimeSpan(start=0.0, end=dur)],
        stem_autopsy=report,
    )
    segs = segment(
        analysis, VideoConfig(cut_mode="bars", min_clip_seconds=3.5, max_clip_seconds=5.0)
    )
    lead_segs = [s for s in segs if s.end <= 4.2]
    chorus_segs = [s for s in segs if s.start >= 4.5]
    assert lead_segs and all(s.type is ShotType.PERFORMANCE for s in lead_segs)
    assert chorus_segs and all(s.type is ShotType.LIPSYNC for s in chorus_segs)


def test_seventy_thirty_metalcore_gates_screamed_verses_while_keeping_clean_chorus() -> None:
    from mvdirector.config import VideoConfig
    from mvdirector.models import HARSH_DELIVERY_CUE, StemAutopsyEvent, StemAutopsyReport
    from mvdirector.planning.segmenter import segment

    # 70% screamed verses [0..14s] + 30% clean sung chorus [14..20s].
    report = StemAutopsyReport(
        stem_active_spans={
            "vocals": [TimeSpan(start=0.0, end=20.0)],
            "drums": [],
            "bass": [],
            "harmony_fx": [],
        },
        events=[
            StemAutopsyEvent(
                event_id="evt_scream_verse",
                stem="vocals",
                type="vocal_delivery_regime",
                audio_start_sec=0.0,
                audio_end_sec=14.0,
                visual_trigger_sec=0.0,
                director_cue=HARSH_DELIVERY_CUE,
                layer="performance_and_framing",
                priority="high",
            )
        ],
    )
    analysis = Analysis(
        duration=20.0,
        tempo_bpm=120.0,
        beats=[0.5 * i for i in range(40)],
        bars=[2.0 * i for i in range(10)],
        bar_intensity=[0.9] * 10,
        vocal_windows=[TimeSpan(start=0.0, end=20.0)],
        stem_autopsy=report,
    )
    profile = tuning.profile_track(analysis=analysis)
    assert profile.harsh_vocals is True
    assert profile.extreme_vocals is True

    segs = segment(
        analysis, VideoConfig(cut_mode="bars", min_clip_seconds=1.8, max_clip_seconds=2.5)
    )
    verse_segs = [s for s in segs if s.end <= 14.0]
    chorus_segs = [s for s in segs if s.start >= 14.0]
    assert verse_segs and all(s.type is ShotType.PERFORMANCE for s in verse_segs)
    assert chorus_segs and all(s.type is ShotType.LIPSYNC for s in chorus_segs)


def test_track_profile_harsh_or_whispered_syncs_extreme_vocals_invariant() -> None:
    assert TrackProfile(harsh_vocals=True).extreme_vocals is True
    assert TrackProfile(whispered_vocals=True).extreme_vocals is True
    assert TrackProfile().extreme_vocals is False


def test_style_clause_split_is_linear_on_long_whitespace_runs() -> None:
    """``\\s+X\\s+`` split patterns backtracked quadratically on pasted whitespace (minutes)."""
    import time

    from mvdirector import tuning as _t

    style = ("growling synth " + " " * 40_000 + "bass with " + " " * 40_000 + "clean vocals, ") * 2
    t0 = time.perf_counter()
    clauses = _t._split_style_clauses(style)
    assert time.perf_counter() - t0 < 2.0
    assert "growling synth bass" in clauses
    harsh, whisper, _fx = _t._detect_text_vocal_delivery(
        style, [f"Intro {' ' * 40_000}- whispered"]
    )
    assert (harsh, whisper) == (False, True)
