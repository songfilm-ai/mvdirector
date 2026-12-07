# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Regression tests ensuring solo tracks with layered harmonies stay single-vocalist."""

from __future__ import annotations

import re
from typing import Any

from mvdirector.config import ProjectConfig
from mvdirector.models import (
    BOTH_VOICES,
    Analysis,
    AudioSlice,
    Character,
    Framing,
    LyricLine,
    Manifest,
    Shot,
    ShotType,
    TimeSpan,
    TrackProfile,
    VocalTurn,
)
from mvdirector.planning.planner import (
    BibleReply,
    CharacterReply,
    SetReply,
    ShotBatchReply,
    ShotCreative,
    WardrobeReply,
    _is_solo_vocal_track,
    _order_characters_primary_first,
    _populate_slice_mutes,
    _resolve_shot_singers,
    build_manifest,
)


def _make_shot(
    shot_id: str,
    start: float,
    end: float,
    shot_type: ShotType = ShotType.LIPSYNC,
    section: str = "Chorus",
) -> Shot:
    return Shot(
        id=shot_id,
        index=0,
        start=start,
        end=end,
        type=shot_type,
        section=section,
        audio_slice=AudioSlice(
            path=f"assets/audio/{shot_id}.wav",
            start=max(0.0, start - 0.25),
            end=end + 0.25,
            head_handle=0.25 if start > 0.0 else 0.0,
        ),
        num_frames=73,
    )


def test_is_solo_vocal_track_respects_auto_solo_multi_and_profile() -> None:
    harmony_solo_analysis = Analysis(
        duration=60.0,
        tempo_bpm=120.0,
        beats=[],
        bars=[],
        bar_intensity=[],
        vocal_windows=[TimeSpan(start=0.0, end=55.0)],
        vocal_turns=[
            VocalTurn(start=0.0, end=20.0, voice="voice_1", median_f0_hz=330.0),
            VocalTurn(start=20.0, end=40.0, voice=BOTH_VOICES, median_f0_hz=None),
            VocalTurn(start=40.0, end=55.0, voice="voice_1", median_f0_hz=345.0),
        ],
        track_profile=TrackProfile(vocal_mode="solo"),
    )

    cfg_auto = ProjectConfig()
    assert _is_solo_vocal_track(cfg_auto, harmony_solo_analysis) is True
    assert (
        _is_solo_vocal_track(
            cfg_auto,
            harmony_solo_analysis,
            style_text=(
                "Indie rock, upbeat driving drums, female lead vocal, layered chorus harmonies"
            ),
        )
        is True
    )

    # Explicit 'multi' overrides auto-detected solo mode.
    cfg_multi = ProjectConfig()
    cfg_multi.planning.vocals = "multi"
    assert _is_solo_vocal_track(cfg_multi, harmony_solo_analysis) is False

    # Explicit multi-singer section tags override solo mode in 'auto'.
    tagged_lyrics = "[Verse 1: Maya]\nFirst line\n[Verse 2: Jonah]\nSecond line"
    assert _is_solo_vocal_track(cfg_auto, harmony_solo_analysis, lyrics_text=tagged_lyrics) is False

    # True two-voice acoustic duet stays multi-singer in 'auto'.
    duet_analysis = Analysis(
        duration=60.0,
        tempo_bpm=100.0,
        beats=[],
        bars=[],
        bar_intensity=[],
        vocal_windows=[TimeSpan(start=0.0, end=55.0)],
        vocal_turns=[
            VocalTurn(start=0.0, end=20.0, voice="voice_1", median_f0_hz=135.0),
            VocalTurn(start=20.0, end=40.0, voice="voice_2", median_f0_hz=290.0),
            VocalTurn(start=40.0, end=55.0, voice=BOTH_VOICES, median_f0_hz=None),
        ],
        track_profile=TrackProfile(vocal_mode="duet"),
    )
    assert _is_solo_vocal_track(cfg_auto, duet_analysis) is False

    # Group / choir / band vocal mode stays multi-performer in 'auto'.
    group_analysis = duet_analysis.model_copy(
        update={"track_profile": TrackProfile(vocal_mode="group")}
    )
    assert _is_solo_vocal_track(cfg_auto, group_analysis) is False

    # Instrumental mode does not falsely force solo lip-sync locking.
    inst_analysis = duet_analysis.model_copy(
        update={"vocal_turns": [], "track_profile": TrackProfile(vocal_mode="instrumental")}
    )
    assert _is_solo_vocal_track(cfg_auto, inst_analysis) is False


def test_resolve_shot_singers_does_not_draft_costar_on_single_voice_plus_harmony() -> None:
    cast = {
        "lead_singer": Character(name="Aria", appearance="20s female indie vocalist"),
        "story_partner": Character(name="Theo", appearance="20s male courier"),
    }
    layered_solo = Analysis(
        duration=40.0,
        tempo_bpm=120.0,
        beats=[],
        bars=[],
        bar_intensity=[],
        vocal_windows=[TimeSpan(start=0.0, end=38.0)],
        vocal_turns=[
            VocalTurn(start=0.0, end=15.0, voice="voice_1", median_f0_hz=320.0),
            VocalTurn(start=15.0, end=30.0, voice=BOTH_VOICES, median_f0_hz=None),
        ],
    )
    chorus_lipsync = _make_shot("s010", 16.0, 20.0, ShotType.LIPSYNC, section="Chorus")
    chorus_perf = _make_shot("s011", 20.0, 24.0, ShotType.PERFORMANCE, section="Chorus")

    # Even with solo_vocals=False, voice_1 + 'both' (no voice_2) never recruits story_partner.
    assert _resolve_shot_singers(chorus_lipsync, layered_solo, cast, voice_map={}) == [
        "lead_singer"
    ]
    assert _resolve_shot_singers(chorus_perf, layered_solo, cast, voice_map={}) == []

    # True acoustic duet (voice_1 + voice_2 + both) still upgrades untagged chorus to duet.
    real_duet = layered_solo.model_copy(
        update={
            "vocal_turns": [
                VocalTurn(start=0.0, end=10.0, voice="voice_1", median_f0_hz=135.0),
                VocalTurn(start=10.0, end=15.0, voice="voice_2", median_f0_hz=295.0),
                VocalTurn(start=15.0, end=30.0, voice=BOTH_VOICES, median_f0_hz=None),
            ]
        }
    )
    assert _resolve_shot_singers(
        chorus_lipsync,
        real_duet,
        cast,
        voice_map={"voice_1": "story_partner", "voice_2": "lead_singer"},
    ) == ["lead_singer", "story_partner"]


def test_order_characters_primary_first_promotes_lead_vocalist() -> None:
    secondary = Character(
        name="City Detective",
        appearance="30s male with weathered jaw, short cropped dark hair, trench coat build.",
    )
    lead = Character(
        name="Nightclub Lead Vocalist",
        appearance="20s female with wavy auburn hair, sharp cheekbones, expressive dark eyes.",
    )

    # 1. Matches top-level bible.appearance.
    ordered_by_appearance = _order_characters_primary_first(
        {"detective": secondary, "singer": lead},
        bible_appearance=lead.appearance,
    )
    assert list(ordered_by_appearance.keys()) == ["singer", "detective"]

    # 2. Falls back to explicit vocalist role label when bible.appearance is blank.
    ordered_by_role = _order_characters_primary_first(
        {"detective": secondary, "singer": lead},
        bible_appearance="",
    )
    assert list(ordered_by_role.keys()) == ["singer", "detective"]

    # 3. Falls back to acoustic vocal register on a solo track when names have no role cue.
    plain_a = Character(name="Devon", appearance="30s male with beard and deep-set eyes.")
    plain_b = Character(name="Elena", appearance="20s female with curly chestnut hair.")
    high_reg_analysis = Analysis(
        duration=30.0,
        tempo_bpm=110.0,
        beats=[],
        bars=[],
        bar_intensity=[],
        vocal_windows=[],
        vocal_turns=[VocalTurn(start=0.0, end=20.0, voice="voice_1", median_f0_hz=340.0)],
    )
    ordered_by_register = _order_characters_primary_first(
        {"devon": plain_a, "elena": plain_b},
        analysis=high_reg_analysis,
        solo_vocals=True,
    )
    assert list(ordered_by_register.keys()) == ["elena", "devon"]

    # 4. Snake_case vocalist id promotes even when display name has no vocalist word.
    ordered_snake = _order_characters_primary_first(
        {
            "rival_guard": Character(name="Guard", appearance="tall figure"),
            "lead_vocalist": Character(name="Aria", appearance="expressive eyes"),
        }
    )
    assert list(ordered_snake.keys()) == ["lead_vocalist", "rival_guard"]

    # 5. Ambiguous appearance tie between two non-first characters preserves original order.
    ordered_tie = _order_characters_primary_first(
        {
            "other": Character(name="Other", appearance="short blonde hair green eyes"),
            "twin_a": Character(
                name="Twin A", appearance="tall dark curly hair brown eyes wool coat"
            ),
            "twin_b": Character(
                name="Twin B", appearance="tall dark curly hair brown eyes linen coat"
            ),
        },
        bible_appearance="tall dark curly hair brown eyes cotton coat",
    )
    assert list(ordered_tie.keys())[0] == "other"

    # 6. Preserves order on ambiguous or true dual-vocalist casts.
    singer_a = Character(name="Lead Vocalist A", appearance="20s male singer.")
    singer_b = Character(name="Lead Vocalist B", appearance="20s female singer.")
    preserved = _order_characters_primary_first(
        {"a": singer_a, "b": singer_b},
        analysis=high_reg_analysis,
        solo_vocals=False,
    )
    assert list(preserved.keys()) == ["a", "b"]


def test_build_manifest_solo_track_with_harmonies_and_costar_never_routes_duet() -> None:
    beats = [round(0.5 * i, 3) for i in range(40)]
    bars = beats[::4]  # 0..18s, duration 20s
    analysis = Analysis(
        duration=20.0,
        tempo_bpm=120.0,
        beats=beats,
        bars=bars,
        bar_intensity=[0.7] * len(bars),
        vocal_windows=[TimeSpan(start=0.0, end=12.0), TimeSpan(start=16.0, end=19.5)],
        vocal_turns=[
            VocalTurn(start=0.0, end=4.0, voice="voice_1", median_f0_hz=335.0),
            VocalTurn(start=4.0, end=12.0, voice=BOTH_VOICES, median_f0_hz=None),
            VocalTurn(start=16.0, end=19.5, voice="voice_1", median_f0_hz=345.0),
        ],
        lyric_lines=[
            LyricLine(
                text="Watching the harbor lights fade", section="Verse 1", start=0.2, end=3.8
            ),
            LyricLine(
                text="Crossing the coastal bridge tonight", section="Chorus", start=4.2, end=11.8
            ),
            LyricLine(text="Waking by the morning tide", section="Outro", start=16.2, end=19.4),
        ],
        track_profile=TrackProfile(vocal_mode="solo"),
    )

    batch_prompts: list[str] = []

    class _SoloWithCostarDirector:
        def complete_json(self, system: str, content: list[dict[str, Any]], schema: Any) -> Any:
            del system
            if schema is BibleReply:
                # Deliberately put the non-singing story character FIRST to verify promotion.
                return BibleReply(
                    concept=(
                        "Solo vocalist travels a coastal rail line searching for an old friend."
                    ),
                    style="35mm cinematic indie drama",
                    palette="cool harbor blue and warm tungsten station lamps",
                    lighting="soft sodium rim light with shallow depth of field",
                    negative_prompt="watermark, text",
                    appearance="20s female singer with long braided hair and warm brown eyes.",
                    characters=[
                        CharacterReply(
                            id="missing_friend",
                            name="Old Friend",
                            appearance="20s male traveler with curly black hair and wire glasses.",
                            wardrobe=[WardrobeReply(id="coat", description="Wool overcoat.")],
                        ),
                        CharacterReply(
                            id="frontwoman",
                            name="Clara (Lead Vocalist)",
                            appearance=(
                                "20s female singer with long braided hair and warm brown eyes."
                            ),
                            wardrobe=[WardrobeReply(id="trench", description="Linen trench coat.")],
                        ),
                    ],
                    settings=[SetReply(name="Pier", description="Foggy wooden harbor pier")],
                )
            text = content[0]["text"]
            batch_prompts.append(text)
            ids = re.findall(r"- id=(s\d+) .*?type=(\w+)", text)
            return ShotBatchReply(
                shots=[
                    ShotCreative(
                        id=sid,
                        type=ShotType(stype),
                        framing=Framing.MEDIUM_CLOSE,
                        setting="Pier",
                        character="missing_friend" if stype == "performance" else "frontwoman",
                        characters=["missing_friend"] if stype == "performance" else ["frontwoman"],
                        still_prompt=(
                            "Old Friend waits by the ferry gate on the foggy harbor pier."
                            if stype == "performance"
                            else "Clara sings passionately along the foggy harbor pier."
                        ),
                        motion_prompt="Dynamic handheld push.",
                    )
                    for sid, stype in ids
                ]
            )

    cfg = ProjectConfig()
    cfg.video.max_clip_seconds = 4.5
    cfg.planning.max_lipsync_share = 0.45
    manifest = build_manifest(
        cfg,
        analysis,
        "[Verse 1]\nWatching the harbor lights fade\n[Chorus]\nCrossing the coastal bridge tonight",
        "Indie soul, upbeat driving drums, female lead vocal, lush layered chorus",
        _SoloWithCostarDirector(),
    )

    # Lead vocalist was promoted ahead of the non-singing story character.
    assert manifest.primary_character_id() == "frontwoman"
    assert list(manifest.characters.keys()) == ["frontwoman", "missing_friend"]

    # Planner never prompted the LLM for a duet.
    assert batch_prompts
    assert all("vocal='together'" not in p for p in batch_prompts)

    lipsync_shots = [s for s in manifest.shots if s.type is ShotType.LIPSYNC]
    perf_shots = [s for s in manifest.shots if s.type is ShotType.PERFORMANCE]
    assert lipsync_shots
    for s in lipsync_shots:
        assert s.character == "frontwoman"
        assert s.singers == ["frontwoman"]
        assert "missing_friend" not in s.singers
    # Non-singing story character can still own performance shots without singing.
    assert any(s.character == "missing_friend" and s.singers == [] for s in perf_shots)


def test_populate_slice_mutes_does_not_mute_solo_handles_across_harmony_boundaries() -> None:
    shot = _make_shot("s002", 4.0, 8.0, ShotType.LIPSYNC, section="Chorus")
    shot.character = "frontwoman"
    shot.characters = ["frontwoman"]
    shot.singers = ["frontwoman"]
    manifest = Manifest(
        title="Solo Harmony",
        duration=12.0,
        fps=24,
        characters={
            "frontwoman": Character(name="Clara", appearance="20s female vocalist"),
            "costar": Character(name="Devon", appearance="20s male friend"),
        },
        shots=[shot],
    )
    analysis = Analysis(
        duration=12.0,
        tempo_bpm=120.0,
        beats=[],
        bars=[],
        bar_intensity=[],
        vocal_windows=[TimeSpan(start=0.0, end=12.0)],
        vocal_turns=[
            VocalTurn(start=0.0, end=4.0, voice="voice_1", median_f0_hz=335.0),
            VocalTurn(start=4.0, end=8.0, voice=BOTH_VOICES, median_f0_hz=None),
            VocalTurn(start=8.0, end=12.0, voice="voice_1", median_f0_hz=340.0),
        ],
    )
    _populate_slice_mutes(manifest, analysis, voice_map={}, solo_vocals=True)
    assert shot.audio_slice.mute_spans == []
