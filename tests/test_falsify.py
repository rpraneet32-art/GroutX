"""Tests for eval.falsify (C10). No audio, no model — stub mode only."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from eval import falsify as fz


# --- constants ----------------------------------------------------------------


def test_q_threshold_is_expected_value():
    assert fz.Q_THRESHOLD == pytest.approx(0.5)


# --- classify -----------------------------------------------------------------


def test_classify_safe_when_q_drops_and_state_changes():
    r = fz.ClipResult(q_clean=0.9, q_damaged=0.3, state_clean=1, state_damaged=3, damage_level=0.8)
    assert fz.classify(r) == "safe"


def test_classify_miss_when_state_changes_but_q_stays():
    r = fz.ClipResult(q_clean=0.9, q_damaged=0.85, state_clean=1, state_damaged=3, damage_level=0.5)
    assert fz.classify(r) == "miss"


def test_classify_unchanged_when_state_stays():
    r = fz.ClipResult(q_clean=0.9, q_damaged=0.3, state_clean=2, state_damaged=2, damage_level=0.8)
    assert fz.classify(r) == "unchanged"


def test_classify_unchanged_when_no_q_drop_and_no_state_change():
    r = fz.ClipResult(q_clean=0.9, q_damaged=0.88, state_clean=0, state_damaged=0, damage_level=0.1)
    assert fz.classify(r) == "unchanged"


# --- rho_d_and_rates ----------------------------------------------------------


def test_rho_d_and_rates_has_expected_keys():
    r = fz.ClipResult(q_clean=0.9, q_damaged=0.1, state_clean=0, state_damaged=1, damage_level=1.0)
    out = fz.rho_d_and_rates([r])
    for key in ("rho_d", "safe_rate", "miss_rate"):
        assert key in out


def test_rho_d_and_rates_empty_raises():
    with pytest.raises(ValueError):
        fz.rho_d_and_rates([])


def test_rho_d_and_rates_values_in_range():
    rng = np.random.default_rng(0)
    results = [
        fz.ClipResult(
            q_clean=float(rng.uniform(0.7, 1.0)),
            q_damaged=float(rng.uniform(0.0, 0.5)),
            state_clean=int(rng.integers(0, 5)),
            state_damaged=int(rng.integers(0, 5)),
            damage_level=float(rng.uniform(0, 1)),
        )
        for _ in range(30)
    ]
    out = fz.rho_d_and_rates(results)
    assert -1.0 <= out["rho_d"] <= 1.0
    assert 0.0 <= out["safe_rate"] <= 1.0
    assert 0.0 <= out["miss_rate"] <= 1.0
    assert out["safe_rate"] + out["miss_rate"] <= 1.0


def test_rho_d_and_rates_all_unchanged_gives_zero_safe_miss():
    results = [
        fz.ClipResult(q_clean=0.9, q_damaged=0.88, state_clean=2, state_damaged=2, damage_level=0.1)
        for _ in range(10)
    ]
    out = fz.rho_d_and_rates(results)
    assert out["safe_rate"] == pytest.approx(0.0)
    assert out["miss_rate"] == pytest.approx(0.0)


# --- damage functions ---------------------------------------------------------


def test_add_noise_keeps_same_length():
    signal = np.random.default_rng(0).uniform(-1, 1, 8000).astype(np.float32)
    out = fz.add_noise(signal, sr=16000, snr_db=10.0)
    assert len(out) == len(signal)


def test_add_noise_output_clipped_to_one():
    signal = np.ones(1000, dtype=np.float32)
    out = fz.add_noise(signal, sr=16000, snr_db=-20.0)  # very noisy
    assert out.max() <= 1.0
    assert out.min() >= -1.0


def test_scale_volume_clips_to_one():
    signal = np.ones(100, dtype=np.float32) * 0.9
    out = fz.scale_volume(signal, factor=2.0)
    assert out.max() <= 1.0


def test_scale_volume_quiet():
    signal = np.ones(100, dtype=np.float32)
    out = fz.scale_volume(signal, factor=0.1)
    assert out.max() == pytest.approx(0.1, abs=1e-5)


def test_lowpass_filter_keeps_same_length():
    signal = np.random.default_rng(1).uniform(-1, 1, 16000).astype(np.float32)
    out = fz.lowpass_filter(signal, sr=16000, cutoff_hz=2000.0)
    assert len(out) == len(signal)


def test_lowpass_filter_attenuates_high_freq():
    sr = 16000
    t = np.linspace(0, 1, sr, endpoint=False).astype(np.float32)
    high_freq = np.sin(2 * np.pi * 6000 * t)  # 6 kHz — above 2 kHz cut-off
    filtered = fz.lowpass_filter(high_freq, sr=sr, cutoff_hz=2000.0)
    assert float(np.abs(filtered).mean()) < float(np.abs(high_freq).mean()) * 0.1


# --- stub_damage_type ---------------------------------------------------------


def test_stub_damage_type_has_required_keys():
    out = fz.stub_damage_type([0.1, 0.5, 1.0])
    for key in ("rho_d", "safe_rate", "miss_rate"):
        assert key in out


def test_stub_damage_type_deterministic():
    a = fz.stub_damage_type([0.1, 0.5, 1.0], seed=7)
    b = fz.stub_damage_type([0.1, 0.5, 1.0], seed=7)
    assert a == b


def test_stub_damage_type_different_seeds():
    a = fz.stub_damage_type([0.1, 0.5, 1.0], seed=1)
    b = fz.stub_damage_type([0.1, 0.5, 1.0], seed=2)
    assert a != b


# --- stub_all -----------------------------------------------------------------


def test_stub_all_has_all_damage_types():
    out = fz.stub_all()
    for key in ("noise", "volume", "pitch", "lowpass"):
        assert key in out


def test_stub_all_each_entry_has_required_keys():
    out = fz.stub_all()
    for dtype, results in out.items():
        for metric in ("rho_d", "safe_rate", "miss_rate"):
            assert metric in results, f"{dtype} missing {metric}"


def test_stub_all_rho_d_in_range():
    out = fz.stub_all()
    for dtype, results in out.items():
        assert -1.0 <= results["rho_d"] <= 1.0, f"{dtype} rho_d out of range"


# --- CLI ----------------------------------------------------------------------


def test_cli_stub_writes_json_and_prints_path(tmp_path, capsys):
    out_path = tmp_path / "falsify.json"
    rc = fz.main(["--out", str(out_path)])
    assert rc == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed["mode"] == "stub"
    assert Path(printed["out"]).exists()


def test_cli_real_mode_prints_not_attempted(capsys):
    rc = fz.main(["--real"])
    assert rc == 2
    err = capsys.readouterr().err
    assert "not attempted" in err


def test_cli_output_json_has_all_damage_types(tmp_path, capsys):
    out_path = tmp_path / "falsify.json"
    fz.main(["--out", str(out_path)])
    payload = json.loads(out_path.read_text(encoding="utf-8"))
    for key in ("noise", "volume", "pitch", "lowpass"):
        assert key in payload
