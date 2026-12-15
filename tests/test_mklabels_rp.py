"""Tests for conversion of required calibration labels to window labels."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from groutx.mklabels_rp import (
    _calibration_rating,
    build_rows,
    load_calibration_split,
    load_segments,
    main,
    write_csv,
)


def _rating(t: int, state: int, *, name: str = "clip.wav", speaker: str = "s01") -> dict[str, str]:
    return {
        "path": f"roleplay/{name}",
        "t": str(t),
        "arousal": "0.25",
        "valence": "-0.5",
        "state": str(state),
        "speaker": speaker,
    }


def _segments() -> dict[str, list[dict[str, float]]]:
    return {
        "clip.wav": [
            {"start_s": 0.0, "end_s": 4.0},
            {"start_s": 4.0, "end_s": 8.0},
            {"start_s": 8.0, "end_s": 12.0},
        ]
    }


def test_expands_calibration_labels_and_ignores_script_cues(tmp_path: Path) -> None:
    cue_file = tmp_path / "segments.csv"
    cue_file.write_text(
        "file,start_s,end_s,state,distress\n"
        "clip.wav,0,4,bad_line,1\n"
        "clip.wav,4,8,calm,0\n"
        "clip.wav,8,12,relative,1\n",
        encoding="utf-8",
    )
    segments = load_segments(cue_file)
    ratings = [_rating(2, 3), _rating(6, 4), _rating(10, 1)]

    rows = build_rows(ratings, segments, {"clip.wav": "s01"})

    assert [row["t"] for row in rows] == [float(t) for t in range(9)]
    assert {row["state"] for row in rows[:4]} == {3}
    assert {row["state"] for row in rows[4:8]} == {4}
    assert {row["state"] for row in rows[8:]} == {1}
    assert {row["arousal"] for row in rows} == {0.25}
    assert {row["valence"] for row in rows} == {-0.5}


def test_blank_rating_is_rejected_instead_of_inferred() -> None:
    row = _rating(2, 3)
    row["arousal"] = ""
    with pytest.raises(ValueError, match="fill required calibration labels"):
        _calibration_rating(row, 2)


def test_rating_time_must_match_a_segment() -> None:
    with pytest.raises(ValueError, match="does not identify one segment"):
        build_rows([_rating(12, 1), _rating(6, 4), _rating(10, 1)], _segments(), {"clip.wav": "s01"})


def test_requires_three_calibration_ratings_per_clip() -> None:
    with pytest.raises(ValueError, match="exactly three calibration ratings"):
        build_rows([_rating(2, 3)], _segments(), {"clip.wav": "s01"})


def test_rejects_speaker_or_split_mismatch() -> None:
    with pytest.raises(ValueError, match="speaker does not match frozen split"):
        build_rows(
            [_rating(2, 3), _rating(6, 4), _rating(10, 1)],
            _segments(),
            {"clip.wav": "s02"},
        )


def test_rating_cannot_include_non_calibration_clip() -> None:
    with pytest.raises(ValueError, match="outside the calibration split"):
        build_rows(
            [_rating(2, 3, name="final.wav"), _rating(6, 4, name="final.wav"), _rating(10, 1, name="final.wav")],
            {"final.wav": _segments()["clip.wav"]},
            {"clip.wav": "s01"},
        )


def test_audio_duration_caps_annotation_overrun(tmp_path: Path) -> None:
    import soundfile as sf
    import numpy as np

    audio_path = tmp_path / "clip.wav"
    sf.write(audio_path, np.zeros(8 * 16000, dtype=np.float32), 16000)
    rows = build_rows(
        [_rating(2, 3), _rating(6, 4), _rating(10, 1)],
        _segments(),
        {"clip.wav": "s01"},
        audio_root=tmp_path,
    )
    # A 8 s file has valid 4 s windows starting at t=0..4.
    assert [row["t"] for row in rows] == [0.0, 1.0, 2.0, 3.0, 4.0]


def test_write_csv_roundtrip(tmp_path: Path) -> None:
    rows = [{
        "path": "roleplay/clip.wav",
        "t": 1.0,
        "arousal": 0.25,
        "valence": -0.5,
        "state": 3,
        "speaker": "s01",
    }]
    out = tmp_path / "calibration.csv"
    write_csv(rows, out)
    with out.open(newline="", encoding="utf-8") as handle:
        read_rows = list(csv.DictReader(handle))
    assert read_rows == [{
        "path": "roleplay/clip.wav",
        "t": "1.0",
        "arousal": "0.25",
        "valence": "-0.5",
        "state": "3",
        "speaker": "s01",
    }]


def test_checked_in_scaffold_has_96_ratings() -> None:
    scaffold = Path("data/labels/calibration.template.csv")
    with scaffold.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 96
    assert len({row["path"] for row in rows}) == 32
    ratings = [_calibration_rating(row, number) for number, row in enumerate(rows, start=2)]
    assert {rating["state"] for rating in ratings} == set(range(5))


def test_split_reader_accepts_frozen_calibration_only(tmp_path: Path) -> None:
    from groutx.mklabels_rp import load_calibration_split

    split = tmp_path / "split.csv"
    split.write_text(
        "file_name,speaker_id,pile\nclip.wav,s01,calibration\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="expected 32 frozen calibration clips"):
        load_calibration_split(split)


def test_scaffold_midpoints_map_to_three_segments_for_all_32_calibration_clips() -> None:
    scaffold = Path("data/labels/calibration.template.csv")
    split = load_calibration_split(Path("data/splits/calibration.csv"))
    segments = load_segments(Path("data/labels/roleplay_segments.csv"))
    with scaffold.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 96
    assert {Path(row["path"]).name for row in rows} == set(split)
    for row in rows:
        name = Path(row["path"]).name
        assert row["speaker"] == split[name]
        t = int(row["t"])
        assert sum(seg["start_s"] <= t < seg["end_s"] for seg in segments[name]) == 1


def test_blank_scaffold_does_not_write_output(tmp_path: Path) -> None:
    out = tmp_path / "calibration.csv"
    blank = tmp_path / "blank.csv"
    with Path("data/labels/calibration.template.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    with blank.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows({**row, "arousal": "", "valence": "", "state": ""} for row in rows)
    result = main([
        "--ratings", str(blank),
        "--segments", "data/labels/roleplay_segments.csv",
        "--split", "data/splits/calibration.csv",
        "--audio", str(tmp_path),
        "--out", str(out),
    ])
    assert result == 2
    assert not out.exists()
