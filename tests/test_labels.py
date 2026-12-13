"""Tests for the C4 label sheet check."""

from __future__ import annotations

import csv
from pathlib import Path

from groutx import labels as lb

CLIPS = [
    {"file": "rp_s03_en_rising_1.wav", "speaker": "s03", "language": "en",
     "scenario": "rising", "needs_human": "yes", "padded": "no", "outcome": "kept"},
    {"file": "rp_s03_hi_promise_1.wav", "speaker": "s03", "language": "hi",
     "scenario": "promise", "needs_human": "no", "padded": "no", "outcome": ""},
]


def write(path: Path, header: tuple[str, ...], rows: list[dict[str, str]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(header))
        writer.writeheader()
        writer.writerows(rows)
    return path


def test_the_shipped_sheets_are_clean():
    report = lb.check()
    assert report["problems"] == []
    assert report["summary"]["clips"] == 62
    assert report["summary"]["padded"] == 1


def test_read_rows_reports_a_missing_column(tmp_path):
    path = write(tmp_path / "clips.csv", ("file", "speaker"), [{"file": "a.wav", "speaker": "s01"}])
    rows, problems = lb.read_rows(path, lb.CLIP_COLUMNS)
    assert rows == []
    assert "no column" in problems[0]


def test_read_rows_reports_a_missing_file(tmp_path):
    rows, problems = lb.read_rows(tmp_path / "none.csv", lb.CLIP_COLUMNS)
    assert rows == []
    assert "no such file" in problems[0]


def test_good_rows_have_no_problems():
    assert lb.clip_problems(CLIPS) == []


def test_unknown_scenario_and_language():
    bad = [dict(CLIPS[0], scenario="anxious", language="fr")]
    problems = lb.clip_problems(bad)
    assert any("anxious" in line for line in problems)
    assert any("not en or hi" in line for line in problems)


def test_rising_must_need_a_human():
    bad = [dict(CLIPS[0], needs_human="no")]
    assert any("needs a human" in line for line in lb.clip_problems(bad))


def test_outcome_must_be_one_the_plan_lists():
    bad = [dict(CLIPS[0], outcome="paid later")]
    assert any("outcome" in line for line in lb.clip_problems(bad))


def test_a_row_reads_the_two_word_scenario():
    """A split from the left gives ``bad``; the row must say ``bad_line``."""
    row = lb.row_for_clip("rp_s03_en_bad_line_1.wav")
    assert row is not None
    assert row["scenario"] == "bad_line"
    assert row["speaker"] == "s03"
    assert lb.clip_problems([row]) == []


def test_a_row_for_a_plain_clip():
    row = lb.row_for_clip("rp_s05_hi_rising_1.wav")
    assert row is not None
    assert row["scenario"] == "rising"
    assert row["needs_human"] == "yes"
    assert row["padded"] == "no"
    assert row["outcome"] == ""


def test_a_name_the_intake_rejects_gets_no_row():
    assert lb.row_for_clip("rp_s06_en_relative_1.wav") is None
    assert lb.row_for_clip("rp_s07_en_calm_1.wav") is None
    assert lb.row_for_clip("mystery.wav") is None


def test_padded_must_be_yes_or_no():
    bad = [dict(CLIPS[0], padded="")]
    assert any("padded must be yes or no" in line for line in lb.clip_problems(bad))


def test_a_padded_clip_is_counted():
    rows = [dict(CLIPS[1], padded="yes")]
    assert lb.summary(rows, [])["padded"] == 1


def test_duplicate_row():
    problems = lb.clip_problems(CLIPS + [dict(CLIPS[0])])
    assert any("two rows" in line for line in problems)


def test_segment_times_and_distress():
    rows = [
        {"file": "rp_s03_en_rising_1.wav", "start_s": "10", "end_s": "5", "state": "distress", "distress": "2"},
    ]
    problems = lb.segment_problems(rows, CLIPS)
    assert any("after start_s" in line for line in problems)
    assert any("0 or 1" in line for line in problems)


def test_segment_must_point_at_a_known_clip():
    rows = [{"file": "rp_s09_en_calm_1.wav", "start_s": "0", "end_s": "5", "state": "calm", "distress": "0"}]
    assert any("no row in the clip sheet" in line for line in lb.segment_problems(rows, CLIPS))


def test_gaps_names_the_clips_without_a_row():
    assert lb.gaps(CLIPS, ["rp_s03_en_rising_1.wav", "rp_s04_hi_calm_1.wav"]) == ["rp_s04_hi_calm_1.wav"]


def test_check_reports_a_gap(tmp_path):
    clips = write(tmp_path / "clips.csv", lb.CLIP_COLUMNS, CLIPS)
    segments = write(tmp_path / "segments.csv", lb.SEGMENT_COLUMNS, [])
    report = lb.check(clips, segments, files=["rp_s04_hi_calm_1.wav"])
    assert report["summary"]["labelled"] == 1
    assert any("rp_s04_hi_calm_1.wav" in line for line in report["problems"])
