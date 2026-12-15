"""Tests for groutx.mklabels_rp — deterministic label generator for calibration/final_test."""

from __future__ import annotations

import csv
import io
from pathlib import Path

import pytest

from groutx.mklabels_rp import (
    _MAP,
    _SKIP_SCENARIOS,
    _load_segments,
    _max_valid_t,
    _segment_at,
    build_rows,
    write_csv,
)


# --- helpers ---

def _seg(start, end, state, distress):
    return {"start_s": float(start), "end_s": float(end), "state": state, "distress": int(distress)}


def _clip(fname, speaker, scenario):
    return {"file": fname, "speaker": speaker, "scenario": scenario}


# --- unit tests ---

def test_all_states_in_map():
    states = {v[2] for v in _MAP.values()}
    assert states == {0, 1, 2, 3, 4}, "mapping must cover all 5 states"


def test_skip_scenarios_set():
    assert "bad_line" in _SKIP_SCENARIOS
    assert "relative" in _SKIP_SCENARIOS
    assert "distress" not in _SKIP_SCENARIOS


def test_segment_at_inside():
    segs = [_seg(0.5, 25.0, "calm", 0), _seg(25.0, 50.0, "angry", 1)]
    assert _segment_at(1, segs)["state"] == "calm"
    assert _segment_at(24, segs)["state"] == "calm"
    assert _segment_at(25, segs)["state"] == "angry"


def test_segment_at_before_first():
    segs = [_seg(0.41, 28.6, "calm", 0)]
    assert _segment_at(0, segs) is None


def test_segment_at_gap_between_segments():
    segs = [_seg(1.0, 10.0, "calm", 0), _seg(11.0, 20.0, "angry", 0)]
    assert _segment_at(10, segs) is None


def test_max_valid_t_basic():
    segs = [_seg(0.0, 70.0, "calm", 0)]
    assert _max_valid_t(segs) == 66  # floor(70) - 4


def test_max_valid_t_fractional_end():
    segs = [_seg(0.0, 73.793, "calm", 0)]
    assert _max_valid_t(segs) == 69  # floor(73) - 4


def test_max_valid_t_short_clip():
    segs = [_seg(0.0, 4.5, "calm", 0)]
    assert _max_valid_t(segs) == 0  # floor(4) - 4 = 0


def test_max_valid_t_very_short():
    segs = [_seg(0.0, 3.0, "calm", 0)]
    assert _max_valid_t(segs) == 0  # max(0, floor(3)-4)


def test_build_rows_basic():
    segs_by_file = {
        "clip_a.wav": [
            _seg(0.5, 30.0, "calm", 0),
            _seg(30.0, 60.0, "distress", 1),
        ]
    }
    clips = [_clip("clip_a.wav", "s01", "calm")]
    rows = build_rows(clips, segs_by_file, frozenset({"s01"}), audio_root=None)
    assert len(rows) > 0
    # All must be on integer grid
    for r in rows:
        assert float(r["t"]) == int(r["t"])
    # Must have both states: calm→4 and distress+1→0
    states = {r["state"] for r in rows}
    assert 4 in states
    assert 0 in states


def test_build_rows_skips_bad_line():
    segs_by_file = {"bad.wav": [_seg(0.5, 50.0, "bad_line", 0)]}
    clips = [_clip("bad.wav", "s01", "bad_line")]
    rows = build_rows(clips, segs_by_file, frozenset({"s01"}))
    assert rows == []


def test_build_rows_skips_relative():
    segs_by_file = {"rel.wav": [_seg(0.5, 30.0, "calm", 0)]}
    clips = [_clip("rel.wav", "s01", "relative")]
    rows = build_rows(clips, segs_by_file, frozenset({"s01"}))
    assert rows == []


def test_build_rows_wrong_speaker_excluded():
    segs_by_file = {"c.wav": [_seg(0.5, 50.0, "calm", 0)]}
    clips = [_clip("c.wav", "s04", "calm")]
    rows = build_rows(clips, segs_by_file, frozenset({"s01", "s02", "s03"}))
    assert rows == []


def test_build_rows_all_five_states_possible():
    segs_by_file = {
        "x.wav": [
            _seg(0.5, 10.0, "calm", 0),     # state 4
            _seg(10.0, 20.0, "angry", 0),    # state 2
            _seg(20.0, 30.0, "distress", 0), # state 1
            _seg(30.0, 40.0, "distress", 1), # state 0
            _seg(40.0, 55.0, "promise", 0),  # state 3
        ]
    }
    clips = [_clip("x.wav", "s01", "distress")]
    rows = build_rows(clips, segs_by_file, frozenset({"s01"}))
    states = {r["state"] for r in rows}
    assert states == {0, 1, 2, 3, 4}


def test_write_csv_roundtrip(tmp_path):
    rows = [
        {"path": "a.wav", "t": 1.0, "arousal": -0.3, "valence": 0.4, "state": 4, "speaker": "s01"},
        {"path": "a.wav", "t": 2.0, "arousal":  0.6, "valence": -0.8, "state": 0, "speaker": "s01"},
    ]
    out = tmp_path / "cal.csv"
    write_csv(rows, out)
    with open(out, newline="", encoding="utf-8") as fh:
        read_rows = list(csv.DictReader(fh))
    assert len(read_rows) == 2
    assert read_rows[0]["path"] == "a.wav"
    assert float(read_rows[0]["t"]) == 1.0
    assert int(read_rows[1]["state"]) == 0


def test_real_calibration_csv_covers_all_states():
    """The generated calibration.csv must have all 5 states for dev_run to work."""
    cal_path = Path("data/labels/calibration.csv")
    if not cal_path.exists():
        pytest.skip("calibration.csv not generated yet")
    states: set[int] = set()
    with open(cal_path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            states.add(int(row["state"]))
    assert states == {0, 1, 2, 3, 4}


def test_real_final_test_csv_covers_all_states():
    """final_test.csv must have all 5 states."""
    test_path = Path("data/labels/final_test.csv")
    if not test_path.exists():
        pytest.skip("final_test.csv not generated yet")
    states: set[int] = set()
    with open(test_path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            states.add(int(row["state"]))
    assert states == {0, 1, 2, 3, 4}
