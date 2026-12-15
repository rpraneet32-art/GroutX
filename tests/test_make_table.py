"""Tests for C12: eval.make_table."""

from __future__ import annotations

import json
import textwrap
from pathlib import Path

import pytest

from eval import make_table
from eval.make_table import (
    _fmt,
    build_table,
    baseline_rows,
    falsify_rows,
    model_rows,
    write_results,
)


# --- _fmt -------------------------------------------------------------------


def test_fmt_float():
    assert _fmt(0.123456) == "0.123"


def test_fmt_int():
    assert _fmt(42) == "42"


def test_fmt_string():
    assert _fmt("not attempted: reason") == "not attempted: reason"


def test_fmt_zero_float():
    assert _fmt(0.0) == "0.000"


# --- build_table ------------------------------------------------------------


_SAMPLE_ROWS = {
    "ccc_arousal": 0.42,
    "ccc_valence": 0.38,
    "uar_state": 0.55,
    "egemaps_uar_state": 0.30,
    "noise_rho_d": 0.90,
    "prohibited_after_latch": 0,
    "threshold_handoff_recall@FAR": "not attempted: reason",
}


def test_build_table_contains_section_headers():
    table = build_table(_SAMPLE_ROWS)
    assert "### Model performance" in table
    assert "### Baselines" in table
    assert "### Robustness" in table
    assert "### Expected impact" in table
    assert "### Threshold baseline (comparison)" in table


def test_build_table_uses_human_labels():
    table = build_table(_SAMPLE_ROWS)
    assert "CCC arousal" in table
    assert "eGeMAPS UAR state" in table
    assert "Noise ρ_D" in table


def test_build_table_formats_floats():
    table = build_table({"ccc_arousal": 0.123456})
    assert "0.123" in table


def test_build_table_passes_through_string_values():
    table = build_table({"ccc_arousal": "not attempted: missing audio"})
    assert "not attempted: missing audio" in table


def test_build_table_unknown_key_shown_raw():
    table = build_table({"some_new_key": 1.0})
    assert "some_new_key" in table


# --- write_results -----------------------------------------------------------


def test_write_results_creates_file(tmp_path, monkeypatch):
    monkeypatch.setattr(make_table, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(make_table, "RESULTS_PATH", tmp_path / "results.md")
    rows = {"ccc_arousal": 0.5, "ccc_valence": 0.4}
    out = write_results(rows, "stub")
    assert out.exists()
    text = out.read_text(encoding="utf-8")
    assert "# GroutX results" in text
    assert "stub" in text


def test_write_results_all_metrics_present(tmp_path, monkeypatch):
    monkeypatch.setattr(make_table, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(make_table, "RESULTS_PATH", tmp_path / "results.md")
    rows = _SAMPLE_ROWS.copy()
    out = write_results(rows, "stub")
    text = out.read_text(encoding="utf-8")
    for key in rows:
        label = make_table._ROW_LABELS.get(key, key)
        assert label in text, f"missing label for key: {key}"


# --- model_rows (stub) -------------------------------------------------------


def test_model_rows_stub_returns_all_keys():
    rows = model_rows(real=False)
    expected = {
        "ccc_arousal", "ccc_valence", "uar_state", "wer",
        "latency_p95_s", "latch_recall", "latch_precision",
        "fairness_gap_gender", "fairness_gap_age", "fairness_gap_language",
        "delta_uar", "flip_rate",
    }
    assert expected.issubset(rows.keys())


def test_model_rows_stub_values_are_float_or_str():
    rows = model_rows(real=False)
    for k, v in rows.items():
        assert isinstance(v, (float, str, int)), f"unexpected type for {k}: {type(v)}"


# --- baseline_rows -----------------------------------------------------------


def test_baseline_rows_stub_returns_all_keys():
    rows = baseline_rows(real=False)
    assert "egemaps_uar_state" in rows
    assert "egemaps_ccc_arousal" in rows
    assert "egemaps_ccc_valence" in rows
    assert "text_only_uar_state" in rows


def test_baseline_rows_real_returns_not_attempted():
    rows = baseline_rows(real=True)
    for k, v in rows.items():
        assert isinstance(v, str) and v.startswith("not attempted")


# --- falsify_rows ------------------------------------------------------------


def test_falsify_rows_stub_returns_all_damage_types():
    rows = falsify_rows(real=False)
    for dtype in ("noise", "volume", "pitch", "lowpass"):
        assert f"{dtype}_rho_d" in rows
        assert f"{dtype}_safe_rate" in rows
        assert f"{dtype}_miss_rate" in rows


def test_falsify_rows_real_missing_file_returns_not_attempted():
    rows = falsify_rows(real=True)
    for k, v in rows.items():
        assert isinstance(v, str) and v.startswith("not attempted")


def test_falsify_rows_real_reads_json(tmp_path, monkeypatch):
    data = {
        "noise": {"rho_d": 0.9, "safe_rate": 0.8, "miss_rate": 0.1},
        "volume": {"rho_d": 0.85, "safe_rate": 0.75, "miss_rate": 0.15},
        "pitch": {"rho_d": 0.88, "safe_rate": 0.78, "miss_rate": 0.12},
        "lowpass": {"rho_d": 0.92, "safe_rate": 0.82, "miss_rate": 0.08},
    }
    fp = tmp_path / "falsify_results.json"
    fp.write_text(json.dumps(data), encoding="utf-8")
    monkeypatch.setattr(make_table, "FALSIFY_PATH", fp)
    rows = falsify_rows(real=True)
    assert rows["noise_rho_d"] == 0.9
    assert rows["volume_safe_rate"] == 0.75
    assert rows["lowpass_miss_rate"] == 0.08


# --- impact_rows / threshold_rows — no .jsonl logs --------------------------


def test_impact_rows_no_logs_returns_not_attempted(monkeypatch, tmp_path):
    monkeypatch.setattr(make_table, "LOGS_DIR", tmp_path)
    rows = make_table.impact_rows()
    for k, v in rows.items():
        if k != "n_calls_used":
            assert isinstance(v, str) and "not attempted" in v, f"{k}: {v!r}"


def test_threshold_rows_no_logs_returns_not_attempted(monkeypatch, tmp_path):
    monkeypatch.setattr(make_table, "LOGS_DIR", tmp_path)
    rows = make_table.threshold_rows()
    for v in rows.values():
        assert isinstance(v, str) and "not attempted" in v


# --- main (CLI) --------------------------------------------------------------


def test_main_stub_exits_zero(tmp_path, monkeypatch):
    monkeypatch.setattr(make_table, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(make_table, "RESULTS_PATH", tmp_path / "results.md")
    monkeypatch.setattr(make_table, "LOGS_DIR", tmp_path)
    ret = make_table.main([])
    assert ret == 0
    assert (tmp_path / "results.md").exists()


def test_main_stub_all_rows_present(tmp_path, monkeypatch):
    monkeypatch.setattr(make_table, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(make_table, "RESULTS_PATH", tmp_path / "results.md")
    monkeypatch.setattr(make_table, "LOGS_DIR", tmp_path)
    make_table.main([])
    text = (tmp_path / "results.md").read_text(encoding="utf-8")
    for key in (
        "ccc_arousal", "ccc_valence", "uar_state", "wer",
        "egemaps_uar_state", "text_only_uar_state",
        "noise_rho_d", "pitch_rho_d",
        "prohibited_after_latch",
        "threshold_handoff_recall@FAR",
    ):
        label = make_table._ROW_LABELS.get(key, key)
        assert label in text, f"missing metric: {key} → {label}"
