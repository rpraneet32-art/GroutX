"""Tests for the plain-threshold baseline (C9 bonus, decision D4)."""

from __future__ import annotations

import pytest

from eval import impact, threshold_baseline
from eval.impact import MIN_N, Call
from tests.test_impact import _labels, _replay


def test_the_plain_rule_second_by_second():
    assert threshold_baseline.threshold_bands([0.1, 0.71, 0.72, 0.9, 0.5]) == [
        "NORMAL",
        "NORMAL",
        "PROTECTED",  # 0.72 itself fires, like spec.D_SHARP
        "PROTECTED",
        "NORMAL",  # no latch: it drops straight back
    ]


def test_baseline_keeps_the_call_but_replaces_the_light():
    call = Call("a.wav", bands=["SLOW DOWN", "PROTECTED"], rho_q=[0.1, 0.1], d=[0.5, 0.8], handed_over=False)
    base = threshold_baseline.as_baseline(call)
    assert base.name == "a.wav"
    assert base.bands == ["NORMAL", "PROTECTED"]
    assert base.handed_over is True


def test_side_by_side_with_groutx(tmp_path):
    """Same calls, two designs. The plain threshold misses a long low plateau
    and never slows down first; GroutX catches both."""
    rows = []
    for i in range(MIN_N):
        _replay(tmp_path, f"rising_{i}.wav", "rising")
        rows.append((f"rising_{i}.wav", "yes", "kept"))
        _replay(tmp_path, f"plateau_{i}.wav", "plateau")
        rows.append((f"plateau_{i}.wav", "yes", "kept"))
        _replay(tmp_path, f"calm_{i}.wav", "calm")
        rows.append((f"calm_{i}.wav", "no", "kept"))
    _labels(tmp_path / "labels.csv", rows)
    calls = impact.read_calls(tmp_path / "logs")
    labels = impact.read_labels(tmp_path / "labels.csv")

    ours = impact.report(calls, labels, "report/runs/E1.txt")
    base = threshold_baseline.report(calls, labels)

    assert ours["handoff_recall@FAR"] == pytest.approx(1.0)
    assert base["threshold_handoff_recall@FAR"] == pytest.approx(0.5)  # plateau never reaches 0.72
    assert ours["handoff_FAR"] == base["threshold_handoff_FAR"] == pytest.approx(0.0)
    assert base["threshold_pretrigger_retreat_share"] == pytest.approx(0.0)  # no middle light
    assert base["threshold_n_calls_used"] == 3 * MIN_N


def test_command_line_without_logs(tmp_path):
    assert threshold_baseline.main(["--logs", str(tmp_path / "missing")]) == 2
