"""Tests for work unit 2.2 heads and the consent gate.

Without CONFIRMED the row source must return NO_SCORE rows: valid rows with
every score at zero. With CONFIRMED it must score normally.
"""

from __future__ import annotations

import numpy as np
import pytest
import soundfile as sf

from groutx import encoder
from groutx.heads import RealRows
from groutx.schema import row_problems

SR = 8_000
NO_MODEL = not (encoder.MODEL_DIR / "config.json").is_file()
NO_MODEL_REASON = (
    "no weights in models/xlsr/; run: python scripts/fetch_model.py "
    "(or --download when the cache is empty)"
)


def _write_bursts(path, seconds: float) -> None:
    """Speech-like audio: tone bursts with quiet gaps, so q can read a floor."""
    t = np.arange(int(seconds * SR)) / SR
    gate = (np.sin(2 * np.pi * 1.5 * t) > 0).astype(float)
    x = 0.3 * np.sin(2 * np.pi * 440.0 * t) * gate
    sf.write(str(path), x.astype(np.float32), SR)


def test_no_consent_gives_zero_rows(tmp_path):
    path = tmp_path / "call.wav"
    _write_bursts(path, 10.0)

    # NO_SCORE means zero rows, not rows full of zeros.
    assert RealRows().rows_from_file(str(path)) == []


def test_a_wrong_answer_also_gives_zero_rows(tmp_path):
    path = tmp_path / "call.wav"
    _write_bursts(path, 6.0)

    assert RealRows(consent_response="NO_SCORE").rows_from_file(str(path)) == []


@pytest.mark.skipif(NO_MODEL, reason=NO_MODEL_REASON)
def test_confirmed_consent_scores_normally(tmp_path):
    path = tmp_path / "call.wav"
    _write_bursts(path, 4.0)

    # heads_path=None keeps this on the seeded path, so the test checks the
    # plumbing and not the trained model.
    table = RealRows(consent_response="CONFIRMED", heads_path=None).rows_from_file(str(path))

    assert len(table) == 1
    row = table[0]
    assert row_problems(row) == []
    # The NO_SCORE row is all zeros. Four separate checks make it impossible
    # for this test to pass on that row.
    assert row.d > 0.0, "d is zero: this is a NO_SCORE row"
    assert row.q > 0.5, f"q={row.q}: bursts should be audible"
    assert row.u > 0.0, "u is zero: this is a NO_SCORE row"
    assert row.r > 0.0, "r is zero: this is a NO_SCORE row"
    assert row.arousal != 0.0 or row.valence != 0.0, "both emotion scores are zero"


class _FixedScore:
    """A stand-in fitted model that always returns one value."""

    def __init__(self, value: float) -> None:
        self.value = value

    def predict(self, X):
        return np.full(len(X), self.value, dtype=float)


class _FixedState:
    """A stand-in state model: every row says distressed, p=0.8."""

    classes_ = np.array([0, 1, 2, 3, 4])

    def predict(self, X):
        return np.zeros(len(X), dtype=int)

    def predict_proba(self, X):
        return np.tile(np.array([0.8, 0.05, 0.05, 0.05, 0.05]), (len(X), 1))


class _FakeEncoder:
    def encode_many(self, windows, sr=None):
        return np.zeros((len(windows), 1024), dtype=np.float32)


def _write_heads(path, split_hash: str = "a" * 64) -> None:
    import joblib

    joblib.dump(
        {
            "arousal": _FixedScore(0.4),
            "valence": _FixedScore(-0.3),
            "state": _FixedState(),
            "n_train": 10,
            "train_split_sha256": split_hash,
            "encoder_layers": 24,
            "embedding_pipeline": "a6-acted-pad-center-roleplay-window-v1",
        },
        path,
    )


def test_rows_use_the_trained_heads_file(tmp_path, monkeypatch):
    import groutx.heads as heads_module

    path = tmp_path / "call.wav"
    _write_bursts(path, 4.0)
    heads_file = tmp_path / "heads.joblib"
    _write_heads(heads_file)
    monkeypatch.setattr(heads_module, "load_encoder", lambda layers=None: _FakeEncoder())

    table = RealRows(
        consent_response="CONFIRMED",
        heads_path=str(heads_file),
        calibrator_path=None,
    ).rows_from_file(str(path))

    assert len(table) == 1
    row = table[0]
    assert row_problems(row) == []
    # These values come from the heads file, not from the seeded vectors.
    assert row.d == 0.8, f"d={row.d}: the heads file was not used"
    assert row.state == 0, f"state={row.state}: the heads file was not used"
    assert row.arousal == 0.4
    assert row.valence == -0.3


def test_a_calibrator_for_another_score_is_not_applied(tmp_path, monkeypatch):
    import groutx.heads as heads_module
    from groutx.isotonic import fit

    path = tmp_path / "call.wav"
    _write_bursts(path, 4.0)
    heads_file = tmp_path / "heads.joblib"
    _write_heads(heads_file)
    calibrator_file = tmp_path / "cal.joblib"
    fit([0.1, 0.9], [0.0, 1.0], source="random-d").save(calibrator_file)
    monkeypatch.setattr(heads_module, "load_encoder", lambda layers=None: _FakeEncoder())

    row = RealRows(
        consent_response="CONFIRMED",
        heads_path=str(heads_file),
        calibrator_path=str(calibrator_file),
    ).rows_from_file(str(path))[0]

    assert row.d == 0.8, "a calibrator fitted on the random score changed the head probability"
