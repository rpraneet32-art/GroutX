"""Tests for the results table (C12, check E5)."""

from __future__ import annotations

import csv
import json
import math

import pytest

from eval import make_table
from eval.impact import MIN_N
from eval.make_table import Row
from tests.test_impact import _labels, _replay


def _is_result(value: object) -> bool:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return math.isfinite(value)
    return isinstance(value, str) and value.startswith("not attempted")


def _by_metric(rows: list[Row]) -> dict[str, Row]:
    return {row.metric: row for row in rows}


# --- 1. A fresh clone: no logs, no model output ------------------------------


@pytest.fixture
def fresh(tmp_path):
    return make_table.build(logs=tmp_path / "logs", metrics_input=tmp_path / "none.json")


def test_fresh_clone_every_row_is_a_number_or_not_attempted(fresh):
    assert len(fresh) == len(make_table.ROWS)
    for row in fresh:
        assert _is_result(row.value), row
        assert row.command and row.data


def test_fresh_clone_still_has_the_e1_number(fresh):
    row = _by_metric(fresh)["prohibited_after_latch"]
    assert row.value == 0
    assert "24000 gate decisions" in row.data
    assert row.command == make_table.CMD_E1


def test_fresh_clone_says_why_each_number_is_missing(fresh):
    rows = _by_metric(fresh)
    assert rows["handoff_recall@FAR"].value == make_table.NO_LOGS
    assert rows["ccc_arousal"].value == make_table.NO_METRICS
    assert rows["delta_uar"].value == make_table.NO_METRICS
    assert rows["flip_rate"].value == make_table.NO_METRICS
    assert rows["egemaps_uar_state"].value.endswith("(C9)")
    assert rows["krippendorff_alpha"].value == "not attempted: single annotator"


def test_the_page_order_is_the_plans(fresh):
    sections = [row.section for row in fresh]
    assert sections == sorted(sections, key=make_table.SECTIONS.index)
    first = [row.metric for row in fresh[:4]]
    assert first == ["prohibited_after_latch", "handoff_recall@FAR", "handoff_FAR", "pretrigger_retreat_share"]


# --- 2. With replayed calls and model output ---------------------------------


@pytest.fixture
def filled(tmp_path):
    rows = []
    for i in range(MIN_N):
        _replay(tmp_path, f"rising_{i}.wav", "rising")
        rows.append((f"rising_{i}.wav", "yes", "kept"))
        _replay(tmp_path, f"calm_{i}.wav", "calm")
        rows.append((f"calm_{i}.wav", "no", "kept"))
    _labels(tmp_path / "labels.csv", rows)

    splits = tmp_path / "splits"
    splits.mkdir()
    with (splits / "calibration.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["file_name", "speaker_id", "pile", "language", "script_id"])
        for file, _, _ in rows:
            writer.writerow([file, "s01", "calibration", "en", "1"])

    metrics = tmp_path / "metrics_inputs.json"
    metrics.write_text(
        json.dumps(
            {
                "arousal": {"truth": [0.1, 0.5, 0.9], "pred": [0.1, 0.5, 0.9]},
                "state": {"truth": [0, 1, 2, 0], "pred": [0, 1, 2, 0]},
                "latency_s": [0.01, 0.02, 0.03],
            }
        ),
        encoding="utf-8",
    )
    return make_table.build(
        logs=tmp_path / "logs", labels=tmp_path / "labels.csv", metrics_input=metrics, splits=splits
    )


def test_filled_numbers_come_through(filled):
    rows = _by_metric(filled)
    assert rows["handoff_recall@FAR"].value == pytest.approx(1.0)
    assert rows["handoff_FAR"].value == pytest.approx(0.0)
    assert rows["ccc_arousal"].value == pytest.approx(1.0)
    assert rows["uar_state"].value == pytest.approx(1.0)
    assert rows["ccc_valence"].value == "not attempted: no valence data"
    for row in filled:
        assert _is_result(row.value), row


def test_filled_data_used_column(filled):
    rows = _by_metric(filled)
    assert rows["handoff_recall@FAR"].data == f"calibration {2 * MIN_N} role-play calls"
    assert rows["threshold_handoff_recall@FAR"].data == f"calibration {2 * MIN_N} role-play calls"
    assert rows["ccc_arousal"].data == "3 windows"
    assert rows["uar_state"].data == "4 windows"
    assert rows["latency_p95_s"].data == "3 updates timed"


# --- 3. The page ------------------------------------------------------------


def test_render_has_four_columns_and_every_row(fresh):
    page = make_table.render(fresh)
    assert page.count("| metric | value | data used | command |") == len(make_table.SECTIONS)
    for row in fresh:
        assert f"| {row.metric} |" in page
    assert page.index("## Expected impact") < page.index("## Extra measures") < page.index("## Model metrics") < page.index("## Baselines")


def test_a_value_that_is_not_a_result_stops_the_build():
    for bad in (None, float("nan"), True, "0.5", "maybe"):
        with pytest.raises(ValueError):
            make_table._check(Row("Model metrics", "x", bad, "d", "c"))


def test_two_builds_give_the_same_file(tmp_path):
    """E5: rebuilding from the same inputs gives the same page, byte for byte."""
    first, second = tmp_path / "a.md", tmp_path / "b.md"
    assert make_table.main(["--out", str(first), "--logs", str(tmp_path / "logs")]) == 0
    assert make_table.main(["--out", str(second), "--logs", str(tmp_path / "logs")]) == 0
    assert first.read_bytes() == second.read_bytes()
    assert first.read_text(encoding="utf-8").startswith("# GroutX results")
