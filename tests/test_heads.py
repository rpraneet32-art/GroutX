"""Tests for work unit 2.2 heads and the consent gate.

Without CONFIRMED the row source must return NO_SCORE rows: valid rows with
every score at zero. With CONFIRMED it must score normally.
"""

from __future__ import annotations

import numpy as np
import soundfile as sf

from groutx.heads import RealRows
from groutx.schema import State, row_problems

SR = 8_000


def _write_bursts(path, seconds: float) -> None:
    """Speech-like audio: tone bursts with quiet gaps, so q can read a floor."""
    t = np.arange(int(seconds * SR)) / SR
    gate = (np.sin(2 * np.pi * 1.5 * t) > 0).astype(float)
    x = 0.3 * np.sin(2 * np.pi * 440.0 * t) * gate
    sf.write(str(path), x.astype(np.float32), SR)


def test_no_consent_gives_no_score_rows(tmp_path):
    path = tmp_path / "call.wav"
    _write_bursts(path, 10.0)

    table = RealRows().rows_from_file(str(path))

    assert len(table) == 7  # 1 + 10 - 4
    for row in table:
        assert row_problems(row) == []
        assert row.arousal == 0.0
        assert row.valence == 0.0
        assert row.d == 0.0
        assert row.q == 0.0
        assert row.u == 0.0
        assert row.r == 0.0
        assert row.state == int(State.NEUTRAL)


def test_a_wrong_answer_also_gives_no_score(tmp_path):
    path = tmp_path / "call.wav"
    _write_bursts(path, 6.0)

    table = RealRows(consent_response="NO_SCORE").rows_from_file(str(path))

    assert len(table) == 3
    assert all(
        row.d == 0.0 and row.q == 0.0 and row.u == 0.0 and row.r == 0.0
        for row in table
    )


def test_confirmed_consent_scores_normally(tmp_path):
    path = tmp_path / "call.wav"
    _write_bursts(path, 4.0)

    table = RealRows(consent_response="CONFIRMED").rows_from_file(str(path))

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
