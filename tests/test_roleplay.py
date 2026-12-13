"""Tests for the C3 intake tool: names from the guide, and the copied WAV."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from groutx import roleplay as rp


def make(path: Path, seconds: float = 1.0, rate: int = 48_000) -> Path:
    """Write a short mono WAV, as a phone or a laptop would."""
    path.parent.mkdir(parents=True, exist_ok=True)
    t = np.arange(int(rate * seconds)) / rate
    sf.write(str(path), 0.1 * np.sin(2 * np.pi * 200 * t), rate)
    return path


# --- names from the guide -------------------------------------------------


def test_canonical_name_keeps_language():
    assert rp.canonical(Path("rp_s06_hi_angry_1.wav")) == ("s06", "hi", "angry", 1)
    assert rp.canonical(Path("Speaker 4 script 2.wav")) is None
    assert rp.find_language("s01 hindi script 3") == "hi"
    assert rp.find_language("s01 script 3") == "en"


def test_script_words_match_the_guide():
    assert [rp.SCRIPTS[n] for n in range(1, 6)] == [
        "calm",
        "angry",
        "rising",
        "distress",
        "promise",
    ]
    assert rp.EXTRAS == ("relative", "bad_line")


def test_find_speaker():
    assert rp.find_speaker("Speaker 3 - script 2") == "s03"
    assert rp.find_speaker("s1_hindi") == "s01"
    assert rp.find_speaker("rp_s06_en_calm_1") == "s06"
    assert rp.find_speaker("no id here") is None


def test_find_script_reads_hinglish_before_english():
    assert rp.find_script("Speaker 3 H4") == (4, "hi")
    assert rp.find_script("speaker 3 script 2") == (2, "en")
    assert rp.find_script("clip 5") == (5, "en")
    assert rp.find_script("nothing") is None


def test_find_scenario():
    assert rp.find_scenario("rp_s03_hi_distress_1") == "distress"
    assert rp.find_scenario("rp_s03_en_bad_line_1") == "bad_line"
    assert rp.find_scenario("rp_s01_en_relative_1") == "relative"
    assert rp.find_scenario("s04_hindi_sincere_promise_2") == "promise"
    assert rp.find_scenario("distressed from the start") == "distress"
    assert rp.find_scenario("plain") is None


def test_needs_human_follows_the_guide():
    assert rp.needs_human("rising") == "yes"
    assert rp.needs_human("distress") == "yes"
    assert rp.needs_human("calm") == "no"
    assert rp.needs_human("promise") == "no"
    assert rp.needs_human("bad_line") == "no"


def test_name_matches_the_guide_example():
    clip = rp.Planned(
        source=Path("x.wav"),
        speaker="s04",
        language="hi",
        scenario="rising",
        needs_human="yes",
    )
    assert clip.name == "rp_s04_hi_rising_1.wav"


def test_promise_version_is_a_label_not_a_name():
    clip = rp.Planned(
        source=Path("x.wav"),
        speaker="s02",
        language="en",
        scenario="promise",
        needs_human="no",
        promise="vague",
    )
    assert clip.name == "rp_s02_en_promise_1.wav"
    assert clip.as_dict()["promise"] == "vague"


def test_expected_clips():
    assert len(rp.expected("s01")) == 10
    assert len(rp.expected("s03")) == 12
    assert ("en", "bad_line") in rp.expected("s03")
    assert ("en", "bad_line") not in rp.expected("s04")


# --- planning and copying -------------------------------------------------


def test_plan_from_phone_folder(tmp_path):
    src = tmp_path / "drive"
    make(src / "Speaker 3" / "rp_s03_en_rising_1.wav")
    make(src / "Speaker 3" / "rp_s03_hi_rising_1.m4a".replace(".m4a", ".wav"))
    make(src / "Speaker 4" / "Speaker 4 script 2.wav")

    planned, unread = rp.plan(src)
    names = sorted(clip.name for clip in planned)
    assert names == [
        "rp_s03_en_rising_1.wav",
        "rp_s03_hi_rising_1.wav",
        "rp_s04_en_angry_1.wav",
    ]
    assert unread == []


def test_second_take_keeps_its_number(tmp_path):
    src = tmp_path / "drive"
    make(src / "s01" / "rp_s01_en_calm_2.wav")
    planned, _ = rp.plan(src)
    assert planned[0].name == "rp_s01_en_calm_2.wav"
    assert planned[0].take == 2


def test_same_script_twice_steps_the_take(tmp_path):
    src = tmp_path / "drive"
    make(src / "a" / "s02 script 1.wav")
    make(src / "b" / "Speaker 2 script 1.wav")
    planned, _ = rp.plan(src)
    assert sorted(clip.name for clip in planned) == [
        "rp_s02_en_calm_1.wav",
        "rp_s02_en_calm_2.wav",
    ]


def test_extra_clip_only_from_s03(tmp_path):
    src = tmp_path / "drive"
    make(src / "s01" / "rp_s01_en_relative_1.wav")
    make(src / "s03" / "rp_s03_en_relative_1.wav")
    planned, unread = rp.plan(src)
    assert [clip.name for clip in planned] == ["rp_s03_en_relative_1.wav"]
    assert any("s03 only" in line for line in unread)


def test_unread_file_is_named(tmp_path):
    src = tmp_path / "drive"
    make(src / "mystery.wav")
    planned, unread = rp.plan(src)
    assert planned == []
    assert "mystery.wav" in unread[0]


def test_missing_lists_the_gaps(tmp_path):
    src = tmp_path / "drive"
    make(src / "s03" / "rp_s03_en_calm_1.wav")
    planned, _ = rp.plan(src)
    gaps = rp.missing(planned, speakers=("s03",))
    assert "s03 en calm" not in gaps
    assert "s03 en calm" not in gaps
    assert "s03 hi calm" in gaps
    assert "s03 en relative" in gaps
    assert len(gaps) == 11


def test_write_makes_16k_mono_wav(tmp_path):
    src = tmp_path / "drive"
    out = tmp_path / "out"
    make(src / "s05" / "Speaker 5 script 4.wav", seconds=1.0, rate=48_000)

    assert rp.run(src, out_dir=out, write=True) == 0
    target = out / "rp_s05_en_distress_1.wav"
    assert target.exists()
    info = sf.info(str(target))
    assert info.samplerate == 16_000
    assert info.channels == 1


def test_run_prints_json_lines(tmp_path, capsys):
    src = tmp_path / "drive"
    make(src / "s06" / "rp_s06_hi_angry_1.wav")
    rp.run(src, out_dir=tmp_path / "out", write=False)
    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    first = lines[0]
    assert first["speaker"] == "s06"
    assert first["language"] == "hi"
    assert first["scenario"] == "angry"
    assert first["file"] == "rp_s06_hi_angry_1.wav"
    assert lines[-1]["dry_run"] is True


def test_short_clip_gets_a_note(tmp_path):
    src = tmp_path / "drive"
    make(src / "s01" / "rp_s01_en_calm_1.wav", seconds=2.0)
    planned, _ = rp.plan(src)
    assert "under 30 s" in planned[0].note


# --- a short clip gets quiet static after the speech ---------------------


def test_pad_static_reaches_the_window():
    x = np.zeros(1_000)
    y = rp.pad_static(x)
    assert len(y) == int(rp.MIN_S * rp.RATE)
    assert np.array_equal(y[:1_000], x)  # the speech is not touched
    level = float(np.sqrt(np.mean(y[1_000:] ** 2)))
    assert 0.0003 < level < 0.01, f"hiss level reads {level:.5f}"  # not silence, not speech


def test_pad_static_leaves_a_long_clip_alone():
    x = np.zeros(int(rp.MIN_S * rp.RATE) + 5_000)
    assert len(rp.pad_static(x)) == len(x)


def test_same_name_gives_the_same_hiss():
    assert np.array_equal(rp.static_fill(100, seed=7), rp.static_fill(100, seed=7))
    assert not np.array_equal(rp.static_fill(100, seed=7), rp.static_fill(100, seed=8))


def test_write_fills_a_short_clip_with_static_when_asked(tmp_path, capsys):
    src = tmp_path / "drive"
    out = tmp_path / "out"
    make(src / "s01" / "rp_s01_en_calm_1.wav", seconds=2.0)

    assert rp.run(src, out_dir=out, write=True, pad=True) == 0
    x, sr = sf.read(str(out / "rp_s01_en_calm_1.wav"))
    assert abs(len(x) / sr - rp.MIN_S) < 0.1
    report = json.loads(capsys.readouterr().out.splitlines()[0])
    assert report["note"].startswith("padded: 2 s clip + 28.0 s of static")


def test_a_short_clip_is_kept_short_by_default(tmp_path):
    src = tmp_path / "drive"
    out = tmp_path / "out"
    make(src / "s01" / "rp_s01_en_calm_1.wav", seconds=2.0)

    assert rp.run(src, out_dir=out, write=True) == 0
    x, sr = sf.read(str(out / "rp_s01_en_calm_1.wav"))
    assert abs(len(x) / sr - 2.0) < 0.1

