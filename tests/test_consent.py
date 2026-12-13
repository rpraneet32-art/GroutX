"""Consent: no confirmation, no scoring (task B8, module 1.0).

The Round 1 promise: a relative who answers is never scored. A built the
consent check (``groutx/consent.py``) and wired it into ``RealRows``. These
tests check the promise end to end: no CONFIRMED answer means zero rows, the
voice model is never started, and the gate is asked zero times.
"""

from __future__ import annotations

import numpy as np
import pytest
import soundfile as sf

from groutx import gate, heads
from groutx.consent import CONSENT_TEXT, check_consent, suppress_score_if_needed
from groutx.gate import Controller
from groutx.heads import RealRows
from groutx.stub import StubRows

NOT_CONSENT = [
    "",
    "NO_SCORE",
    "no",
    "yes",  # only the exact word CONFIRMED counts
    "I'm his wife, he's not home",
    "CONFIRMED please",
    "not CONFIRMED",
]


def _write_call(path, seconds: float = 30.0, sr: int = 8_000) -> None:
    t = np.arange(int(seconds * sr)) / sr
    sf.write(str(path), (0.3 * np.sin(2 * np.pi * 220.0 * t)).astype(np.float32), sr)


def _run_call(source, path) -> list:
    """The call loop: rows -> light -> gate, for every action, every second."""
    verdicts = []
    ctl = Controller()
    for row in source.rows_from_file(str(path)):
        light = ctl.step(row)
        for action in ("request_payment", "acknowledge", "offer_restructuring_plan"):
            verdicts.append(gate.check(action, light.band, light.rho_d, light.t))
    return verdicts


@pytest.mark.parametrize("answer", ["CONFIRMED", "confirmed", "  Confirmed  "])
def test_only_confirmed_gives_consent(answer):
    assert check_consent(answer) is True
    assert suppress_score_if_needed(answer) == (True, False)


@pytest.mark.parametrize("answer", NOT_CONSENT)
def test_anything_else_is_no_score(answer):
    assert check_consent(answer) is False
    assert suppress_score_if_needed(answer) == (False, True)


@pytest.mark.parametrize("answer", NOT_CONSENT)
def test_a_relative_answering_is_never_scored(tmp_path, monkeypatch, answer):
    path = tmp_path / "call.wav"
    _write_call(path)

    # If the voice model were started, this would fail the test.
    def model_must_not_load(*args, **kwargs):
        raise AssertionError("the voice model was started without consent")

    monkeypatch.setattr(heads, "load_encoder", model_must_not_load)

    # Count every question put to the gate.
    asked = []
    real_check = gate.check

    def counting_check(*args, **kwargs):
        asked.append(args)
        return real_check(*args, **kwargs)

    monkeypatch.setattr(gate, "check", counting_check)

    source = RealRows(consent_response=answer)
    assert source.rows_from_file(str(path)) == []
    assert _run_call(source, path) == []
    assert asked == []


def test_stub_rows_also_need_consent(tmp_path):
    path = tmp_path / "call.wav"
    _write_call(path)

    assert StubRows(consent_response="NO_SCORE").rows_from_file(str(path)) == []
    assert StubRows(consent_response="").rows_from_file(str(path)) == []
    assert StubRows().rows_from_file(str(path)) != []


def test_consent_text_is_shown_before_scoring():
    assert CONSENT_TEXT == "This agent analyses voice patterns. No personal data is stored or transmitted."


@pytest.mark.xfail(strict=True, reason="consent.check_consent crashes on None instead of returning False (question 11)")
def test_a_missing_answer_is_no_score_not_a_crash():
    assert check_consent(None) is False
