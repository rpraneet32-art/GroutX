"""Tests for eval.prepare_inputs (C8). No model, no audio, no downloads."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from eval import prepare_inputs as pi
from eval import run_metrics


# --- delta_uar_and_flip -------------------------------------------------------


def test_delta_uar_zero_when_attack_is_identical():
    truth = np.array([0, 1, 2, 3, 4] * 4, dtype=int)
    pred = np.array([0, 1, 2, 3, 4] * 4, dtype=int)
    delta, flip = pi.delta_uar_and_flip(truth, pred, pred)
    assert delta == pytest.approx(0.0)
    assert flip == 0.0


def test_delta_uar_positive_when_attack_hurts():
    truth = np.array([0, 1, 2, 3, 4] * 4, dtype=int)
    pred_clean = truth.copy()
    pred_attack = np.zeros_like(truth)  # all wrong
    delta, _ = pi.delta_uar_and_flip(truth, pred_clean, pred_attack)
    assert delta > 0.0


def test_flip_rate_counts_changed_predictions():
    pred_clean = np.array([0, 1, 2, 3, 4], dtype=int)
    pred_attack = np.array([0, 1, 2, 4, 4], dtype=int)  # one changed
    truth = pred_clean.copy()
    _, flip = pi.delta_uar_and_flip(truth, pred_clean, pred_attack)
    assert flip == pytest.approx(0.2)


# --- build_stub ---------------------------------------------------------------


def test_build_stub_has_required_keys():
    out = pi.build_stub(n=20)
    for key in ("arousal", "valence", "state", "attack"):
        assert key in out, f"missing key {key!r}"


def test_build_stub_state_values_are_valid_integers():
    out = pi.build_stub(n=30)
    for label in out["state"]["truth"] + out["state"]["pred"]:
        assert isinstance(label, int)
        assert 0 <= label < pi.N_STATES


def test_build_stub_arousal_in_range():
    out = pi.build_stub(n=30)
    for key in ("truth", "pred"):
        for v in out["arousal"][key]:
            assert -1.0 <= v <= 1.0


def test_build_stub_attack_section_has_pitch_keys():
    attack = pi.build_stub(n=10)["attack"]
    for key in ("delta_uar_pitch_up", "delta_uar_pitch_down", "flip_rate_pitch_up", "flip_rate_pitch_down"):
        assert key in attack


def test_build_stub_prosody_and_content_swap_not_attempted():
    attack = pi.build_stub(n=10)["attack"]
    assert attack["prosody_flattening"] == "not attempted"
    assert attack["content_swap"] == "not attempted"


def test_build_stub_pitch_steps_are_the_plan_values():
    attack = pi.build_stub()["attack"]
    assert attack["pitch_up_steps"] == pytest.approx(pi.PITCH_UP_STEPS)
    assert attack["pitch_down_steps"] == pytest.approx(pi.PITCH_DOWN_STEPS)


def test_build_stub_deterministic_with_same_seed():
    assert pi.build_stub(n=10, seed=7) == pi.build_stub(n=10, seed=7)


def test_build_stub_different_with_different_seeds():
    a = pi.build_stub(n=10, seed=1)
    b = pi.build_stub(n=10, seed=2)
    assert a["state"]["truth"] != b["state"]["truth"]


# --- write_inputs + CLI -------------------------------------------------------


def test_write_inputs_creates_valid_json(tmp_path):
    out = pi.write_inputs(pi.build_stub(n=5), tmp_path / "inputs.json")
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert "state" in payload and "attack" in payload


class _CaptureEncoder:
    def encode_many(self, windows, sr):
        rows = np.asarray(windows, dtype=np.float32)
        return rows[:, :2]


def test_embed_signal_can_embed_only_requested_windows():
    signal = np.arange(8 * 8000, dtype=np.float32)
    full = pi._embed_signal(signal, _CaptureEncoder())
    picked = pi._embed_signal(signal, _CaptureEncoder(), [1, 3])
    assert np.array_equal(picked, full[[1, 3]])


def test_cli_stub_writes_json_and_prints_path(tmp_path, capsys):
    out_path = tmp_path / "inputs.json"
    assert pi.main(["--out", str(out_path)]) == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed["mode"] == "stub"
    assert Path(printed["out"]).exists()


def test_cli_real_mode_requires_confirmation_before_opening_test_data(tmp_path, capsys):
    labels = tmp_path / "must-not-be-opened.csv"
    out_path = tmp_path / "metrics_inputs.json"
    assert pi.main(["--real", "--labels", str(labels), "--out", str(out_path)]) == 2
    assert "freeze the scoring pipeline first" in capsys.readouterr().err
    assert not out_path.exists()


def test_confirmation_requires_real_mode(capsys):
    assert pi.main(["--confirm-final-test"]) == 2
    assert "requires --real" in capsys.readouterr().err


# --- run_metrics integration --------------------------------------------------


def test_report_reads_delta_uar_and_flip_rate():
    sections = pi.build_stub(n=30)
    table = run_metrics.report(sections)
    assert isinstance(table["delta_uar"], float)
    assert isinstance(table["flip_rate"], float)
    assert table["delta_uar"] >= 0.0
    assert 0.0 <= table["flip_rate"] <= 1.0


def test_report_returns_not_attempted_when_attack_missing():
    sections = {"state": {"truth": [0, 1], "pred": [0, 1]}}
    table = run_metrics.report(sections)
    assert "not attempted" in str(table["delta_uar"])
    assert "not attempted" in str(table["flip_rate"])


def test_report_delta_uar_is_worst_case_of_up_and_down():
    sections = pi.build_stub(n=30)
    sections["attack"]["delta_uar_pitch_up"] = 0.05
    sections["attack"]["delta_uar_pitch_down"] = 0.12
    table = run_metrics.report(sections)
    assert table["delta_uar"] == pytest.approx(0.12)


def test_report_flip_rate_is_worst_case():
    sections = pi.build_stub(n=30)
    sections["attack"]["flip_rate_pitch_up"] = 0.08
    sections["attack"]["flip_rate_pitch_down"] = 0.15
    table = run_metrics.report(sections)
    assert table["flip_rate"] == pytest.approx(0.15)
