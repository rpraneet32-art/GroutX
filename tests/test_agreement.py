"""Tests for the C4 second labeller check: Krippendorff's alpha."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from groutx import agreement as ag

CLIP_SHEET = ag.ROOT / "data" / "labels" / "roleplay_labels.csv"


def sheet(path: Path, rows: list[dict[str, str]]) -> Path:
    """Write a segment sheet with the real columns."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(ag.COLUMNS))
        writer.writeheader()
        writer.writerows(rows)
    return path


def seg(name: str, start: float, end: float, state: str, distress: str = "0") -> dict[str, str]:
    return {"file": name, "start_s": str(start), "end_s": str(end), "state": state, "distress": distress}


# --- the number itself ----------------------------------------------------


def test_the_same_labels_every_second_give_one():
    pairs = [("calm", "calm"), ("calm", "calm"), ("angry", "angry")]
    assert ag.alpha(pairs) == 1.0


def test_two_people_who_swap_the_labels_score_minus_a_half():
    """Do = 1, chance = 2/3, so alpha = 1 - 1.5."""
    assert ag.alpha([("calm", "angry"), ("angry", "calm")]) == -0.5


def test_one_label_everywhere_has_no_measurable_alpha():
    """Chance agreement is 1, so the ratio is undefined: report no number."""
    assert ag.alpha([("calm", "calm"), ("calm", "calm")]) is None


def test_a_unit_with_one_coder_is_left_out():
    assert ag.alpha([("calm", "calm"), ("angry", "angry"), ("calm", "")]) == 1.0
    assert ag.alpha([("calm", "")]) is None  # one unit, one label: undefined


# --- reading the sheets ---------------------------------------------------


def test_a_second_is_taken_from_the_segment_that_covers_it():
    rows = [seg("a.wav", 0, 3, "calm"), seg("a.wav", 3, 5, "angry")]
    seconds = ag.per_second(rows)
    assert [seconds["a.wav"][n]["state"] for n in (0, 1, 2, 3, 4)] == [
        "calm",
        "calm",
        "calm",
        "angry",
        "angry",
    ]


def test_a_half_second_still_counts_as_a_second():
    seconds = ag.per_second([seg("a.wav", 0.0, 1.5, "calm")])
    assert sorted(seconds["a.wav"]) == [0, 1]


def test_rows_with_no_times_are_a_plan_not_a_fault():
    rows, problems = ag.read_segments(ag.SHEET_B)
    assert problems == []
    assert rows == []  # the shipped second sheet has the plan only


def test_a_bad_time_is_a_problem(tmp_path):
    path = sheet(tmp_path / "b.csv", [seg("a.wav", 5, 2, "calm")])
    rows, problems = ag.read_segments(path)
    assert rows == []
    assert any("after start_s" in line for line in problems)


@pytest.mark.parametrize(
    ("start", "end"),
    [("nan", "3"), ("0", "nan"), ("inf", "3"), ("0", "inf"), ("-inf", "3"), ("0", "-inf")],
)
def test_non_finite_times_are_rejected(tmp_path, start, end):
    path = sheet(tmp_path / "non_finite.csv", [seg("a.wav", start, end, "calm")])
    rows, problems = ag.read_segments(path)
    assert rows == []
    assert any("finite numbers" in line for line in problems)


def test_overlapping_segments_are_rejected_and_do_not_produce_alpha(tmp_path):
    first = sheet(
        tmp_path / "overlap.csv",
        [seg("a.wav", 0, 2, "calm"), seg("a.wav", 1, 3, "angry")],
    )
    second = sheet(tmp_path / "second.csv", [seg("a.wav", 0, 3, "calm")])

    rows, problems = ag.read_segments(first)
    assert len(rows) == 2
    assert any("overlapping segments" in line for line in problems)

    report = ag.compare(first, second)
    assert report["status"] == ag.INVALID
    assert report["shared_seconds"] == 0
    assert report["alpha"] is None
    assert report["problems"]


def test_a_cut_that_is_not_on_a_whole_second_is_no_fault():
    """0.410-28.645 and 28.645-49.332 both touch second 28: the longer one wins."""
    rows = [seg("a.wav", 0.410, 28.645, "calm"), seg("a.wav", 28.645, 49.332, "angry")]
    seconds = ag.per_second(rows)
    assert seconds["a.wav"][28]["state"] == "calm"  # 28.0-28.645 is longer than 28.645-29.0
    assert seconds["a.wav"][29]["state"] == "angry"


def test_per_second_refuses_to_overwrite_an_existing_segment_label():
    rows = [seg("a.wav", 0, 2, "calm"), seg("a.wav", 1, 3, "angry")]
    with pytest.raises(ValueError, match="overlapping segment coverage"):
        ag.per_second(rows)


def test_a_missing_column_is_reported(tmp_path):
    path = tmp_path / "b.csv"
    path.write_text("file,start_s\n", encoding="utf-8")
    _, problems = ag.read_segments(path)
    assert "no column" in problems[0]


def test_two_sheets_are_compared_second_by_second(tmp_path):
    first = sheet(tmp_path / "a.csv", [seg("a.wav", 0, 3, "calm"), seg("a.wav", 3, 6, "distress", "1")])
    second = sheet(tmp_path / "b.csv", [seg("a.wav", 0, 3, "calm"), seg("a.wav", 3, 6, "distress", "1")])
    report = ag.compare(first, second)
    assert report["status"] == "measured"
    assert report["shared_seconds"] == 6
    assert report["by_field"]["state"]["alpha"] == 1.0
    assert report["by_field"]["distress"]["alpha"] == 1.0


def test_the_sheets_may_cut_the_clip_in_different_places(tmp_path):
    """The first person marks 0-6 as calm; the second marks 0-2 calm, 2-6 angry."""
    first = sheet(tmp_path / "a.csv", [seg("a.wav", 0, 6, "calm")])
    second = sheet(tmp_path / "b.csv", [seg("a.wav", 0, 2, "calm"), seg("a.wav", 2, 6, "angry")])
    report = ag.compare(first, second)
    assert report["shared_seconds"] == 6
    assert report["by_field"]["state"]["units"] == 6
    assert report["by_field"]["state"]["agree"] == 2


def test_one_labeller_gives_the_plan_line(tmp_path):
    first = sheet(tmp_path / "a.csv", [seg("a.wav", 0, 3, "calm")])
    second = sheet(tmp_path / "b.csv", [])
    report = ag.compare(first, second)
    assert report["status"] == ag.SINGLE
    assert report["alpha"] is None


def test_two_people_who_labelled_other_clips_give_no_number(tmp_path):
    first = sheet(tmp_path / "a.csv", [seg("a.wav", 0, 3, "calm")])
    second = sheet(tmp_path / "b.csv", [seg("b.wav", 0, 3, "calm")])
    assert ag.compare(first, second)["status"] == ag.NO_OVERLAP


# --- the shipped files ----------------------------------------------------


def test_the_second_sheet_ships_with_a_plan_and_no_labels():
    with open(ag.SHEET_B, newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) * 3 >= 100  # about 100 segments at three per clip
    assert all(row["file"] and not row["start_s"] and not row["state"] for row in rows)
    with open(CLIP_SHEET, newline="", encoding="utf-8") as handle:
        known = {row["file"] for row in csv.DictReader(handle)}
    assert {row["file"] for row in rows} <= known


def test_the_shipped_sheets_hold_no_second_labeller_yet():
    report = ag.compare()
    assert report["status"] == ag.SINGLE


def test_the_cli_prints_the_number(tmp_path, capsys):
    first = sheet(tmp_path / "a.csv", [seg("a.wav", 0, 2, "calm"), seg("a.wav", 2, 4, "angry")])
    second = sheet(tmp_path / "b.csv", [seg("a.wav", 0, 2, "calm"), seg("a.wav", 2, 4, "angry")])
    assert ag.main(["--a", str(first), "--b", str(second)]) == 0
    out = capsys.readouterr().out.strip().splitlines()
    report = json.loads("\n".join(out[:-1]))
    assert report["alpha"] == 1.0
    assert out[-1].startswith("alpha = 1.000")
