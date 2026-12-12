"""Tests for the case flag (task B9, module 3.6, decision D2)."""

from __future__ import annotations

import json

import pytest

from groutx import case, gate, stub
from groutx.actions import ACTIONS
from groutx.case import CaseRecorder, clear_flag, opening_band, read_flag
from groutx.gate import Controller
from groutx.schema import ActionClass, Band


def _run_call(scenario: str, recorder: CaseRecorder | None = None, opening: Band = Band.NORMAL):
    ctl = Controller(opening=opening)
    lights = []
    for row in stub.rows(180, scenario):
        light = ctl.step(row)
        lights.append(light)
        if recorder is not None:
            recorder.observe(light)
    return lights


def test_three_calls_flag_refuse_then_open_in_slow_down(tmp_path):
    # Call 1: distress rises to PROTECTED, so the flag is written.
    assert opening_band("C001", tmp_path).band is Band.NORMAL
    recorder = CaseRecorder("C001", tmp_path)
    lights = _run_call("rising", recorder)
    assert recorder.flagged
    flag = read_flag("C001", tmp_path)
    first = next(x for x in lights if x.band is Band.PROTECTED)
    assert flag["case_id"] == "C001"
    assert flag["t"] == first.t
    assert flag["time"] == gate.hhmmss(first.t)
    assert flag["band"] == "PROTECTED"
    assert flag["cleared"] is False

    # Call 2: not cleared yet, so the call is refused.
    refused = opening_band("C001", tmp_path)
    assert refused.may_call is False
    assert refused.band is None
    assert refused.reason == (
        f"NO_CALL: case C001 flagged {flag['reason_code']} at {flag['time']}; needs human review"
    )

    # A human clears it.
    cleared = clear_flag("C001", "Priya (team lead)", tmp_path)
    assert cleared["cleared"] is True
    assert cleared["cleared_by"] == "Priya (team lead)"
    assert cleared["cleared_at"]

    # Call 3: opens in SLOW DOWN, never drops to NORMAL, and pressure is denied.
    opening = opening_band("C001", tmp_path)
    assert opening.may_call is True
    assert opening.band is Band.SLOW_DOWN
    for light in _run_call("calm", opening=opening.band):
        assert light.band is not Band.NORMAL
        for action, cls in ACTIONS.items():
            if cls is ActionClass.PRESSURE:
                assert not gate.check(action, light.band, light.rho_d, light.t).allowed


def test_flag_is_written_once_at_the_first_protected_second(tmp_path):
    recorder = CaseRecorder("C002", tmp_path)
    lights = _run_call("spike", recorder)
    protected = [x for x in lights if x.band is Band.PROTECTED]
    assert len(protected) > 1
    assert read_flag("C002", tmp_path)["t"] == protected[0].t


def test_a_calm_call_writes_no_flag(tmp_path):
    recorder = CaseRecorder("C003", tmp_path)
    _run_call("calm", recorder)
    assert recorder.flagged is False
    assert not (tmp_path / "C003.json").exists()
    assert opening_band("C003", tmp_path).band is Band.NORMAL


def test_reason_code_says_spike_or_plateau(tmp_path):
    for case_id, scenario, code in [("S1", "spike", "DISTRESS_SPIKE"), ("S2", "plateau", "DISTRESS_PLATEAU")]:
        _run_call(scenario, CaseRecorder(case_id, tmp_path))
        assert read_flag(case_id, tmp_path)["reason_code"] == code


def test_a_new_protected_call_flags_a_cleared_case_again(tmp_path):
    _run_call("spike", CaseRecorder("C004", tmp_path))
    clear_flag("C004", "reviewer", tmp_path)
    _run_call("spike", CaseRecorder("C004", tmp_path), opening=Band.SLOW_DOWN)
    assert read_flag("C004", tmp_path)["cleared"] is False
    assert opening_band("C004", tmp_path).may_call is False


def test_unreadable_flag_refuses_the_call(tmp_path):
    (tmp_path / "C005.json").write_text("{ not json", encoding="utf-8")
    opening = opening_band("C005", tmp_path)
    assert opening.may_call is False
    assert opening.reason.startswith("NO_CALL: case C005 has an unreadable flag")


def test_flag_file_is_plain_json(tmp_path):
    _run_call("spike", CaseRecorder("C006", tmp_path))
    data = json.loads((tmp_path / "C006.json").read_text(encoding="utf-8"))
    assert set(data) == {"case_id", "time", "t", "band", "rho_D", "reason_code", "cleared", "flagged_at"}


@pytest.mark.parametrize("bad_id", ["", "../secrets", "a/b", "C 1", "x" * 65, None])
def test_bad_case_id_is_refused(tmp_path, bad_id):
    with pytest.raises(ValueError):
        CaseRecorder(bad_id, tmp_path)


def test_clear_needs_a_flag_and_a_reviewer(tmp_path):
    with pytest.raises(FileNotFoundError):
        clear_flag("C007", "reviewer", tmp_path)
    _run_call("spike", CaseRecorder("C007", tmp_path))
    with pytest.raises(ValueError):
        clear_flag("C007", "  ", tmp_path)


def test_default_folder_is_cases():
    assert case.CASES_DIR.name == "cases"
