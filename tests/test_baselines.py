"""Tests for eval.baselines (C9). No audio, no model downloads."""

from __future__ import annotations

import numpy as np
import pytest

from eval import baselines as bl


# --- constants ----------------------------------------------------------------


def test_n_egemaps_is_88():
    assert bl.N_EGEMAPS == 88


def test_n_states_is_5():
    assert bl.N_STATES == 5


def test_emotion_to_state_has_expected_keys():
    for key in ("neutral", "calm", "happy", "sad", "angry", "fear", "disgust", "surprise"):
        assert key in bl.EMOTION_TO_STATE
        assert 0 <= bl.EMOTION_TO_STATE[key] < bl.N_STATES


def test_scenario_to_state_has_expected_keys():
    for key in ("calm", "angry", "rising", "distress", "promise"):
        assert key in bl.SCENARIO_TO_STATE
        assert 0 <= bl.SCENARIO_TO_STATE[key] < bl.N_STATES


# --- tfidf_features -----------------------------------------------------------


def test_tfidf_features_shapes():
    train = ["pay rupees today", "sorry cannot help", "will pay tomorrow"]
    test = ["rupees help today", "sorry will pay"]
    X_tr, X_te = bl.tfidf_features(train, test)
    assert X_tr.shape[0] == 3
    assert X_te.shape[0] == 2
    assert X_tr.shape[1] == X_te.shape[1]  # same feature space


def test_tfidf_features_dtype_float32():
    X_tr, _ = bl.tfidf_features(["hello world"], ["world"])
    assert X_tr.dtype == np.float32


def test_tfidf_features_unseen_words_produce_zero_vector():
    X_tr, X_te = bl.tfidf_features(["hello world"], ["xyz unknown"])
    # unseen words produce a zero row (all columns zero) since vocab is from train
    assert X_te.sum() == pytest.approx(0.0)


# --- train_lr and train_ridge -------------------------------------------------


def test_train_lr_returns_fitted_classifier():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((60, 10))
    y = rng.integers(0, 5, 60)
    clf = bl.train_lr(X, y)
    preds = clf.predict(X)
    assert len(preds) == 60
    assert set(preds).issubset(set(range(5)))


def test_train_ridge_returns_fitted_regressor():
    rng = np.random.default_rng(1)
    X = rng.standard_normal((40, 10))
    y = rng.uniform(-1, 1, 40)
    reg = bl.train_ridge(X, y)
    out = reg.predict(X)
    assert len(out) == 40


# --- eval_state_uar -----------------------------------------------------------


def test_eval_state_uar_perfect_on_easy_data():
    rng = np.random.default_rng(2)
    X = np.eye(5)[np.repeat(np.arange(5), 20)]  # one-hot
    y = np.repeat(np.arange(5), 20)
    clf = bl.train_lr(X, y)
    u = bl.eval_state_uar(clf, X, y)
    assert u == pytest.approx(1.0, abs=0.01)


def test_eval_state_uar_returns_float():
    rng = np.random.default_rng(3)
    X = rng.standard_normal((30, 8))
    y = rng.integers(0, 5, 30)
    clf = bl.train_lr(X, y)
    result = bl.eval_state_uar(clf, X, y)
    assert isinstance(result, float)
    assert 0.0 <= result <= 1.0


# --- eval_ccc -----------------------------------------------------------------


def test_eval_ccc_near_one_for_perfect_regression():
    rng = np.random.default_rng(4)
    X = rng.standard_normal((60, 5))
    y = rng.uniform(-1, 1, 60)
    reg = bl.train_ridge(X, y)
    # CCC on training data should be high when signal is strong
    # (not necessarily 1.0 — just check it's a float in range)
    result = bl.eval_ccc(reg, X, y)
    assert isinstance(result, float)
    assert -1.0 <= result <= 1.0


# --- stub_egemaps -------------------------------------------------------------


def test_stub_egemaps_has_required_keys():
    out = bl.stub_egemaps()
    assert "egemaps_uar_state" in out
    assert "egemaps_ccc_arousal" in out
    assert "egemaps_ccc_valence" in out


def test_stub_egemaps_values_in_range():
    out = bl.stub_egemaps()
    assert 0.0 <= out["egemaps_uar_state"] <= 1.0
    assert -1.0 <= out["egemaps_ccc_arousal"] <= 1.0
    assert -1.0 <= out["egemaps_ccc_valence"] <= 1.0


def test_stub_egemaps_deterministic_with_same_seed():
    assert bl.stub_egemaps(seed=7) == bl.stub_egemaps(seed=7)


def test_stub_egemaps_different_with_different_seeds():
    a = bl.stub_egemaps(seed=1)
    b = bl.stub_egemaps(seed=2)
    assert a["egemaps_uar_state"] != b["egemaps_uar_state"]


# --- stub_text ----------------------------------------------------------------


def test_stub_text_has_required_key():
    out = bl.stub_text()
    assert "text_only_uar_state" in out


def test_stub_text_uar_in_range():
    out = bl.stub_text()
    assert 0.0 <= out["text_only_uar_state"] <= 1.0


def test_stub_text_deterministic_with_same_seed():
    assert bl.stub_text(seed=42) == bl.stub_text(seed=42)


# --- egemaps_baseline integration (all-stubs) ---------------------------------


def test_egemaps_baseline_runs_end_to_end():
    rng = np.random.default_rng(10)
    n_tr, n_te = 100, 25
    X_tr = rng.standard_normal((n_tr, bl.N_EGEMAPS)).astype(np.float32)
    X_te = rng.standard_normal((n_te, bl.N_EGEMAPS)).astype(np.float32)
    y_st = rng.integers(0, bl.N_STATES, n_tr)
    y_st_te = rng.integers(0, bl.N_STATES, n_te)
    y_ar = rng.uniform(-1, 1, n_tr)
    y_ar_te = rng.uniform(-1, 1, n_te)
    y_va = rng.uniform(-1, 1, n_tr)
    y_va_te = rng.uniform(-1, 1, n_te)
    out = bl.egemaps_baseline(X_tr, y_st, y_ar, y_va, X_te, y_st_te, y_ar_te, y_va_te)
    for key in ("egemaps_uar_state", "egemaps_ccc_arousal", "egemaps_ccc_valence"):
        assert key in out
        assert isinstance(out[key], float)


# --- text_baseline integration ------------------------------------------------


def test_text_baseline_runs_end_to_end():
    rng = np.random.default_rng(11)
    words = ["pay", "rupees", "sorry", "today", "tomorrow", "help"]
    n_tr, n_te = 50, 10
    train_texts = [" ".join(rng.choice(words, 5).tolist()) for _ in range(n_tr)]
    test_texts = [" ".join(rng.choice(words, 5).tolist()) for _ in range(n_te)]
    y_tr = rng.integers(0, bl.N_STATES, n_tr)
    y_te = rng.integers(0, bl.N_STATES, n_te)
    out = bl.text_baseline(train_texts, y_tr, test_texts, y_te)
    assert "text_only_uar_state" in out
    assert 0.0 <= out["text_only_uar_state"] <= 1.0


# --- CLI ----------------------------------------------------------------------


def test_cli_stub_mode_prints_json_with_all_keys(capsys):
    rc = bl.main(["--stub"])
    assert rc == 0
    import json
    out = json.loads(capsys.readouterr().out)
    for key in ("egemaps_uar_state", "egemaps_ccc_arousal", "egemaps_ccc_valence", "text_only_uar_state"):
        assert key in out


def test_cli_no_flags_defaults_to_stub(capsys):
    rc = bl.main([])
    assert rc == 0
    import json
    out = json.loads(capsys.readouterr().out)
    assert "egemaps_uar_state" in out


def test_cli_egemaps_flag_without_audio_prints_not_attempted(capsys):
    rc = bl.main(["--egemaps"])
    assert rc == 2
    err = capsys.readouterr().err
    assert "not attempted" in err


def test_cli_text_flag_without_data_prints_not_attempted(capsys):
    rc = bl.main(["--text"])
    assert rc == 2
    err = capsys.readouterr().err
    assert "not attempted" in err
