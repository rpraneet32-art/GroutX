"""Tests for the C4 label sheet check."""

from __future__ import annotations

import csv
import json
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


# --- the Audacity import --------------------------------------------------

CLIP = "rp_s01_en_calm_1.wav"


def export(tmp_path: Path, text: str) -> Path:
    """Write an Audacity label export: start, end and name, tab-separated."""
    path = tmp_path / "labels.txt"
    path.write_text(text, encoding="utf-8")
    return path


def test_an_export_becomes_segment_rows(tmp_path):
    path = export(tmp_path, "0.000000\t2.500000\tcalm\n2.500000\t6.000000\tdistress 1\n")
    rows, problems = lb.rows_from_audacity(path, CLIP)
    assert problems == []
    assert [row["state"] for row in rows] == ["calm", "distress"]
    assert [row["distress"] for row in rows] == ["0", "1"]
    assert rows[0]["file"] == CLIP
    assert rows[1]["start_s"] == "2.500"
    assert lb.segment_problems(rows, [{"file": CLIP}]) == []


def test_a_third_column_and_an_explicit_zero_are_fine(tmp_path):
    path = export(tmp_path, "1\t2\tcalm 0\t\n")  # older exports carry a 3rd column
    rows, problems = lb.rows_from_audacity(path, CLIP)
    assert problems == []
    assert (rows[0]["state"], rows[0]["distress"]) == ("calm", "0")


def test_a_label_with_no_name_is_a_fault(tmp_path):
    path = export(tmp_path, "0\t2\t\n")
    rows, problems = lb.read_audacity(path)
    assert rows == []
    assert any("needs a tab" in line for line in problems)


def test_a_bad_number_is_a_fault(tmp_path):
    path = export(tmp_path, "zero\t2\tcalm\n")
    _, problems = lb.read_audacity(path)
    assert any("must be numbers" in line for line in problems)


def test_end_must_be_after_start(tmp_path):
    path = export(tmp_path, "6\t2\tcalm\n")
    _, problems = lb.read_audacity(path)
    assert any("end must be after start" in line for line in problems)


def test_distress_must_be_zero_or_one(tmp_path):
    path = export(tmp_path, "0\t2\tcalm 2\n")
    _, problems = lb.read_audacity(path)
    assert any("distress must be 0 or 1" in line for line in problems)


def test_two_labels_may_not_overlap(tmp_path):
    path = export(tmp_path, "0\t4\tcalm\n2\t6\tangry\n")
    _, problems = lb.rows_from_audacity(path, CLIP)
    assert any("starts inside" in line for line in problems)


def test_the_import_replaces_the_rows_of_one_clip_only(tmp_path):
    clips = write(tmp_path / "clips.csv", lb.CLIP_COLUMNS, CLIPS + [dict(CLIPS[0], file=CLIP)])
    segments = write(tmp_path / "segments.csv", lb.SEGMENT_COLUMNS, [])
    first = export(tmp_path, "0\t3\tcalm\n3\t6\tdistress 1\n")

    report = lb.import_segments(first, CLIP, segments, write=True)
    assert report["problems"] == []
    assert report["rows_in_sheet"] == 2

    # The same clip again replaces its rows; another clip keeps its own.
    again = export(tmp_path, "0\t6\tcalm\n")
    lb.import_segments(first, CLIP, segments, write=True)
    lb.import_segments(again, "rp_s03_en_rising_1.wav", segments, write=True)
    report = lb.check(clips, segments)
    assert report["problems"] == []
    assert report["summary"]["segments"] == 2


def test_the_import_writes_nothing_without_write(tmp_path):
    segments = write(tmp_path / "segments.csv", lb.SEGMENT_COLUMNS, [])
    path = export(tmp_path, "0\t3\tcalm\n")
    report = lb.import_segments(path, CLIP, segments, write=False)
    assert report["rows"] == 1
    assert "written" not in report
    assert segments.read_text(encoding="utf-8").strip() == (
        "file,start_s,end_s,state,distress,arousal,valence"
    )


# --- the state word, and the seconds nobody labelled ----------------------


def seg_row(
    start: float,
    end: float,
    state: str = "calm",
    distress: str = "0",
    arousal: str = "",
    valence: str = "",
) -> dict[str, str]:
    return {
        "file": CLIP,
        "start_s": str(start),
        "end_s": str(end),
        "state": state,
        "distress": distress,
        "arousal": arousal,
        "valence": valence,
    }


def test_a_state_the_guide_does_not_list_is_a_fault():
    """A typo must not pass: 'distres' would lower alpha for no good reason."""
    problems = lb.segment_problems([seg_row(0, 2, "distres")], [{"file": CLIP}])
    assert any("did you mean distress" in line for line in problems)


def test_a_state_the_guide_lists_is_fine():
    for name in ("calm", "angry", "rising", "distress", "promise", "relative", "bad_line"):
        assert lb.segment_problems([seg_row(0, 2, name)], [{"file": CLIP}]) == []


def test_the_import_rejects_a_state_the_guide_does_not_list(tmp_path):
    path = export(tmp_path, "0\t3\tdistres 1\n")
    rows, problems = lb.read_audacity(path)
    assert rows == []
    assert any("did you mean distress" in line for line in problems)


def test_uncovered_seconds_are_reported():
    rows = [seg_row(0, 10), seg_row(20, 30)]
    assert lb.uncovered(rows, {CLIP: 30.0}) == [
        {"file": CLIP, "clip_s": 30.0, "uncovered_s": 10.0}
    ]


def test_a_fully_labelled_clip_has_no_gap():
    assert lb.uncovered([seg_row(0, 12.5), seg_row(12.5, 30)], {CLIP: 30.0}) == []


def test_a_clip_with_no_segment_is_uncovered_from_end_to_end():
    assert lb.uncovered([], {CLIP: 21.0}) == [{"file": CLIP, "clip_s": 21.0, "uncovered_s": 21.0}]


def test_two_labels_that_overlap_do_not_count_a_second_twice():
    rows = [seg_row(0, 20), seg_row(10, 30)]
    assert lb.covered(rows) == [(0.0, 30.0)]
    assert lb.uncovered(rows, {CLIP: 30.0}) == []


def test_an_outcome_word_the_guide_does_not_list_is_a_fault():
    problems = lb.clip_problems([dict(CLIPS[0], outcome="keept")])
    assert any("did you mean kept" in line for line in problems)


def test_an_outcome_word_may_be_in_capitals():
    assert lb.clip_problems([dict(CLIPS[0], outcome="Kept")]) == []


def test_an_empty_outcome_is_counted_not_a_fault():
    assert lb.clip_problems([dict(CLIPS[0], outcome="")]) == []
    assert lb.summary([dict(CLIPS[0], outcome="")], [])["no_outcome"] == 1
    assert lb.summary([dict(CLIPS[0], outcome="kept")], [])["no_outcome"] == 0


def test_check_counts_the_rows_with_no_outcome(tmp_path):
    clips = write(tmp_path / "clips.csv", lb.CLIP_COLUMNS, [dict(CLIPS[0], file=CLIP, outcome="")])
    segments = write(tmp_path / "segments.csv", lb.SEGMENT_COLUMNS, [])
    report = lb.check(clips, segments)
    assert report["problems"] == []
    assert report["summary"]["no_outcome"] == 1


def test_progress_marks_a_clip_done_only_with_segments_and_an_outcome():
    clips = [
        dict(CLIPS[0], file=CLIP, outcome="kept"),
        dict(CLIPS[0], file="rp_s03_hi_promise_1.wav", outcome=""),
    ]
    rows = lb.progress(clips, [seg_row(0, 5)])
    assert rows[0] == {"file": CLIP, "segments": 1, "outcome": "kept", "done": "yes"}
    assert rows[1]["segments"] == 0
    assert rows[1]["done"] == "no"
    assert lb.progress_summary(rows) == {
        "clips": 2,
        "with_segments": 1,
        "with_outcome": 1,
        "done": 1,
    }


def test_progress_is_not_done_when_only_the_segments_are_there():
    clips = [dict(CLIPS[0], file=CLIP, outcome="")]
    rows = lb.progress(clips, [seg_row(0, 5), seg_row(5, 9)])
    assert rows[0]["segments"] == 2
    assert rows[0]["done"] == "no"


def test_the_progress_flag_prints_every_clip(tmp_path, capsys):
    clips = write(tmp_path / "clips.csv", lb.CLIP_COLUMNS, [dict(CLIPS[0], file=CLIP, outcome="")])
    segments = write(tmp_path / "segments.csv", lb.SEGMENT_COLUMNS, [seg_row(0, 5)])
    code = lb.main(["--clips", str(clips), "--segments", str(segments), "--progress"])
    report = json.loads(capsys.readouterr().out)
    assert code == 0
    assert report["progress"][0]["segments"] == 1
    assert report["progress_summary"]["done"] == 0


def test_the_todo_flag_hides_the_clips_that_are_done(tmp_path, capsys):
    clips = write(
        tmp_path / "clips.csv",
        lb.CLIP_COLUMNS,
        [dict(CLIPS[0], file=CLIP, outcome="kept"), dict(CLIPS[0], file="rp_s03_hi_promise_1.wav", outcome="")],
    )
    segments = write(tmp_path / "segments.csv", lb.SEGMENT_COLUMNS, [seg_row(0, 5)])
    lb.main(["--clips", str(clips), "--segments", str(segments), "--progress", "--todo"])
    report = json.loads(capsys.readouterr().out)
    assert [row["file"] for row in report["progress"]] == ["rp_s03_hi_promise_1.wav"]
    assert report["progress_summary"]["done"] == 1


def test_check_reports_the_uncovered_seconds(tmp_path):
    clips = write(tmp_path / "clips.csv", lb.CLIP_COLUMNS, [dict(CLIPS[0], file=CLIP)])
    segments = write(tmp_path / "segments.csv", lb.SEGMENT_COLUMNS, [seg_row(0, 20)])
    report = lb.check(clips, segments, durations={CLIP: 30.0})
    assert report["problems"] == []
    assert report["uncovered_s"] == 10.0
    assert report["uncovered"][0]["file"] == CLIP


# --- the two targets that A7 fits (C-Q8) ---------------------------------


def test_the_shipped_segment_sheet_has_the_rating_columns():
    """C-Q8: the sheet carries arousal and valence, empty until C marks them."""
    rows, problems = lb.read_rows(lb.SEGMENTS, lb.SEGMENT_COLUMNS)
    assert problems == []
    assert len(rows) == 186
    assert lb.segment_problems(rows, lb.read_rows(lb.CLIPS, lb.CLIP_COLUMNS)[0]) == []


def test_an_empty_rating_is_not_a_fault():
    assert lb.segment_problems([seg_row(0, 5)], [{"file": CLIP}]) == []


def test_a_rating_inside_the_range_is_fine():
    rows = [seg_row(0, 5, arousal="0.30", valence="-1.0"), seg_row(5, 9, arousal="-1.0", valence="1")]
    assert lb.segment_problems(rows, [{"file": CLIP}]) == []


def test_a_rating_outside_the_range_is_a_fault():
    rows = [seg_row(0, 5, arousal="1.5", valence="-2")]
    problems = lb.segment_problems(rows, [{"file": CLIP}])
    assert any("arousal 1.5 is outside" in line for line in problems)
    assert any("valence -2 is outside" in line for line in problems)


def test_a_rating_that_is_not_a_number_is_a_fault():
    rows = [seg_row(0, 5, valence="high")]
    problems = lb.segment_problems(rows, [{"file": CLIP}])
    assert any("valence must be a number" in line for line in problems)


def test_the_summary_counts_the_segments_with_a_rating():
    segments = [seg_row(0, 5, arousal="0.2"), seg_row(5, 9, arousal="0.4", valence="0.1")]
    counts = lb.summary(CLIPS, segments)
    assert counts["segments_with_arousal"] == 2
    assert counts["segments_with_valence"] == 1


def test_a_second_import_keeps_the_ratings_of_the_same_segment(tmp_path):
    """A re-mark must not throw away a number C typed by hand."""
    segments = write(
        tmp_path / "segments.csv",
        lb.SEGMENT_COLUMNS,
        [seg_row(0, 3, arousal="0.5", valence="-0.5")],
    )
    report = lb.import_segments(export(tmp_path, "0.000000\t3.000000\tcalm\n"), CLIP, segments, write=True)
    assert report["problems"] == []
    rows, _ = lb.read_rows(segments, lb.SEGMENT_COLUMNS)
    assert (rows[0]["arousal"], rows[0]["valence"]) == ("0.5", "-0.5")
