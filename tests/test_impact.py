"""Tests for the Expected-impact rows (C11, work unit 5.4)."""

from __future__ import annotations

import csv
import json

import numpy as np
import pytest
import soundfile as sf

from eval import impact
from eval.impact import Call, MIN_N
from groutx import simulate
from groutx.stub import StubRows

N, S, P = "NORMAL", "SLOW DOWN", "PROTECTED"


def _calls(bands_list, handed=None, r=None):
    handed = handed or [False] * len(bands_list)
    r = r or [[] for _ in bands_list]
    return [
        Call(name=f"c{i}.wav", bands=list(b), rho_q=[0.1] * len(b), r=list(rr), handed_over=h)
        for i, (b, h, rr) in enumerate(zip(bands_list, handed, r))
    ]


# --- 1. pretrigger_retreat_share ---------------------------------------------


def test_retreat_share_counts_slow_down_before_the_first_protected():
    calls = _calls(
        [
            [N, S, P],  # retreated first
            [N, S, S, P, S],  # retreated first
            [N, P, S],  # jumped straight to PROTECTED: no retreat
            [S, P],  # retreated first
            [N, N, P],  # no retreat
            [N, S, N],  # never PROTECTED: not counted at all
        ]
    )
    assert impact.pretrigger_retreat_share(calls) == pytest.approx(3 / 5)


def test_retreat_share_needs_enough_calls():
    calls = _calls([[S, P]] * (MIN_N - 1))
    assert impact.pretrigger_retreat_share(calls) == f"not attempted at n = {MIN_N - 1}"


# --- 2. handoff_recall@FAR ---------------------------------------------------


def test_handoff_recall_and_false_alarm_rate():
    calls = _calls([[N]] * 10, handed=[True, True, True, True, False, True, False, False, False, False])
    needs = [True] * 5 + [False] * 5
    recall, far = impact.handoff_recall_far(calls, needs)
    assert recall == pytest.approx(4 / 5)
    assert far == pytest.approx(1 / 5)


def test_handoff_small_groups_are_not_attempted():
    calls = _calls([[N]] * 7)
    recall, far = impact.handoff_recall_far(calls, [True] * 3 + [False] * 4)
    assert recall == "not attempted at n = 3"
    assert far == "not attempted at n = 4"


# --- 3. false_alarm_cost -----------------------------------------------------


def test_false_alarm_cost_counts_held_seconds_and_poor_audio():
    calls = [
        Call("a.wav", bands=[N, S, S, P], rho_q=[0.3, -0.2, 0.1, 0.2]),  # 3 held, 1 from audio
        Call("b.wav", bands=[N, N, N, N], rho_q=[0.3, 0.3, 0.3, 0.3]),
        Call("c.wav", bands=[S, S, N, N], rho_q=[-0.4, -0.4, 0.3, 0.3]),  # 2 held, 2 from audio
        Call("d.wav", bands=[N, N, N, N], rho_q=[0.3] * 4),
        Call("e.wav", bands=[N, N, N, N], rho_q=[0.3] * 4),
        Call("yes.wav", bands=[P, P, P, P], rho_q=[0.3] * 4),  # needs a human: not counted
    ]
    held, from_audio = impact.false_alarm_cost(calls, [False] * 5 + [True])
    assert held == pytest.approx(5 / 20)
    assert from_audio == pytest.approx(3 / 5)


def test_false_alarm_cost_with_nothing_held():
    calls = _calls([[N, N]] * MIN_N)
    held, from_audio = impact.false_alarm_cost(calls, [False] * MIN_N)
    assert held == 0.0
    assert from_audio == "not attempted: no held seconds"


# --- 4. r_auroc --------------------------------------------------------------


def test_r_auroc_perfect_separation():
    r = [[0.9, 0.8]] * 5 + [[0.1, 0.2]] * 5
    calls = _calls([[N, N]] * 10, r=r)
    assert impact.r_auroc(calls, [True] * 5 + [False] * 5) == pytest.approx(1.0)


def test_r_auroc_without_r_in_the_log():
    calls = _calls([[N]] * 10)
    assert impact.r_auroc(calls, [True] * 5 + [False] * 5) == "not attempted: the event log has no r"


def test_r_auroc_with_too_few_broken_promises():
    calls = _calls([[N]] * 10, r=[[0.5]] * 10)
    assert impact.r_auroc(calls, [True] * 7 + [False] * 3) == "not attempted at n = 3"


# --- 5. prohibited_after_latch, from the saved E1 run ------------------------


def test_prohibited_after_latch_reads_the_e1_file():
    assert impact.prohibited_after_latch("report/runs/E1.txt") == 0


def test_prohibited_after_latch_without_the_file(tmp_path):
    assert impact.prohibited_after_latch(tmp_path / "none.txt").startswith("not attempted: no E1 output")
    bad = tmp_path / "E1.txt"
    bad.write_text("108 passed\n", encoding="utf-8")
    assert impact.prohibited_after_latch(bad).startswith("not attempted: no prohibited_after_latch line")


# --- 6. End to end: replayed calls -> logs -> rows ---------------------------


def _replay(folder, name, scenario, consent="CONFIRMED"):
    path = folder / name
    sf.write(str(path), np.zeros(8_000 * 120, dtype=np.int16), 8_000)
    simulate.run(
        path,
        source=StubRows(scenario),
        log_dir=folder / "logs",
        call_id=name.removesuffix(".wav"),
        out=lambda *a, **k: None,
        consent_response=consent,
    )


def _labels(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["file", "speaker", "language", "scenario", "needs_human", "padded", "outcome"])
        writer.writeheader()
        for file, need, outcome in rows:
            writer.writerow(
                {"file": file, "speaker": "s01", "language": "en", "scenario": "x",
                 "needs_human": need, "padded": "no", "outcome": outcome}
            )


@pytest.fixture
def replayed(tmp_path):
    rows = []
    for i in range(MIN_N):
        _replay(tmp_path, f"rising_{i}.wav", "rising")
        rows.append((f"rising_{i}.wav", "yes", "kept"))
        _replay(tmp_path, f"dead_{i}.wav", "dead_line")
        rows.append((f"dead_{i}.wav", "no", "kept"))
    _replay(tmp_path, "relative.wav", "calm", consent="NO_SCORE")  # never scored
    rows.append(("relative.wav", "no", "abrupt_end"))
    _replay(tmp_path, "mystery.wav", "calm")  # scored but has no label
    _labels(tmp_path / "labels.csv", rows)
    return tmp_path


def test_end_to_end_rows_from_replayed_calls(replayed):
    table = impact.report(
        impact.read_calls(replayed / "logs"),
        impact.read_labels(replayed / "labels.csv"),
        "report/runs/E1.txt",
    )
    assert table["prohibited_after_latch"] == 0
    assert table["handoff_recall@FAR"] == pytest.approx(1.0)  # every rising call was handed over
    assert table["handoff_FAR"] == pytest.approx(0.0)  # no dead line was handed over
    assert table["pretrigger_retreat_share"] == pytest.approx(1.0)  # SLOW DOWN came first
    assert table["false_alarm_cost"] == pytest.approx(1.0)  # a dead line is held all call...
    assert table["false_alarm_cost_from_audio"] == pytest.approx(1.0)  # ...because of poor audio
    assert table["r_auroc"] == "not attempted: the event log has no r"
    assert table["n_calls_used"] == 2 * MIN_N
    assert table["n_calls_needs_human"] == MIN_N
    assert table["n_calls_not_scored"] == 1
    assert table["n_calls_unlabelled"] == 1


def test_unheard_distress_is_never_handed_over(tmp_path):
    """A known limit, measured, not hidden: distress we cannot hear stays in
    SLOW DOWN with protection unavailable, so the agent never transfers it."""
    _replay(tmp_path, "unheard.wav", "unheard_distress")
    (call,) = impact.read_calls(tmp_path / "logs")
    assert call.scored and not call.handed_over
    assert set(call.bands) == {S}


def test_command_line(replayed, capsys, tmp_path):
    out = tmp_path / "impact.json"
    code = impact.main(
        ["--logs", str(replayed / "logs"), "--labels", str(replayed / "labels.csv"), "--json", str(out)]
    )
    assert code == 0
    printed = capsys.readouterr().out
    assert "handoff_recall@FAR: 1.000" in printed
    assert "r_auroc: not attempted: the event log has no r" in printed
    assert json.loads(out.read_text(encoding="utf-8"))["n_calls_used"] == 2 * MIN_N


def test_command_line_without_logs(tmp_path):
    assert impact.main(["--logs", str(tmp_path / "missing")]) == 2
