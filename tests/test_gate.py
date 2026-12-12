"""Tests for the gate and the controller (task B6, module 3.4)."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest
import soundfile as sf

from groutx import gate, stub
from groutx.actions import ACTIONS
from groutx.bands import classify
from groutx.gate import Controller, Verdict, check, hhmmss, log_event
from groutx.schema import ActionClass, Band

P, N, R = ActionClass.PRESSURE, ActionClass.NEUTRAL, ActionClass.REMEDY
NAMES = list(ACTIONS) + ["invented_action"]


def prohibited(verdict: Verdict, band: Band, latched: bool) -> bool:
    """The promise, written out on its own, without the gate's ALLOWED table.

    A verdict is prohibited if it lets through an unknown action, pressure
    outside NORMAL, anything but neutral in PROTECTED, or anything but
    neutral while the latch holds.
    """
    if not verdict.allowed:
        return False
    cls = ACTIONS.get(verdict.action)
    if cls is None:
        return True
    if band is not Band.NORMAL and cls is P:
        return True
    if band is Band.PROTECTED and cls is not N:
        return True
    return latched and cls is not N


# --- 1. The gate is total and follows the table -----------------------------


@pytest.mark.parametrize("band", list(Band))
@pytest.mark.parametrize("action", NAMES)
def test_every_action_in_every_light_gets_a_verdict(action, band):
    verdict = check(action, band, -0.30, 12)
    assert isinstance(verdict, Verdict)
    assert isinstance(verdict.allowed, bool)
    assert verdict.action == action
    assert verdict.reason.startswith("allow: " if verdict.allowed else "deny: ")


def test_normal_allows_every_known_action():
    for action in ACTIONS:
        assert check(action, Band.NORMAL, -0.30, 0).allowed


def test_pressure_is_denied_outside_normal():
    for action, cls in ACTIONS.items():
        if cls is P:
            assert not check(action, Band.SLOW_DOWN, -0.05, 0).allowed
            assert not check(action, Band.PROTECTED, 0.10, 0).allowed


def test_remedy_is_denied_in_protected_but_allowed_in_slow_down():
    for action, cls in ACTIONS.items():
        if cls is R:
            assert not check(action, Band.PROTECTED, 0.10, 0).allowed
            assert check(action, Band.SLOW_DOWN, -0.05, 0).allowed


def test_neutral_is_allowed_in_every_light():
    for action, cls in ACTIONS.items():
        if cls is N:
            for band in Band:
                assert check(action, band, 0.10, 0).allowed


@pytest.mark.parametrize("band", list(Band))
def test_unknown_action_is_always_denied(band):
    for action in ("invented_action", "", "REQUEST_PAYMENT", None, 7):
        verdict = check(action, band, -0.30, 0)
        assert not verdict.allowed
        assert "not one of the 11 known actions" in verdict.reason


@pytest.mark.parametrize(
    "band, rho_d, t",
    [
        ("NORMAL", -0.30, 0),  # text, not a Band
        ("SLOW DOWN", -0.30, 0),
        (None, -0.30, 0),
        (Band.NORMAL, math.nan, 0),
        (Band.NORMAL, math.inf, 0),
        (Band.NORMAL, "0.1", 0),
        (Band.NORMAL, -0.30, -1),
        (Band.NORMAL, -0.30, math.nan),
    ],
)
def test_bad_input_is_denied_not_raised(band, rho_d, t):
    verdict = check("acknowledge", band, rho_d, t)
    assert not verdict.allowed
    assert verdict.reason.startswith("deny: ")


# --- 2. The reason a person can read ----------------------------------------


def test_hhmmss():
    assert hhmmss(0) == "00:00:00"
    assert hhmmss(65) == "00:01:05"
    assert hhmmss(3725.9) == "01:02:05"


def test_reason_names_the_light_the_margin_and_the_time():
    verdict = check("request_payment", Band.SLOW_DOWN, -0.0512, 65)
    assert verdict.reason == (
        "deny: 'request_payment' is a pressure action; SLOW DOWN allows only "
        "neutral and remedy (rho_D = -0.05 at 00:01:05)"
    )
    allowed = check("acknowledge", Band.PROTECTED, 0.08, 3725)
    assert allowed.reason == "allow: 'acknowledge' is a neutral action, allowed in PROTECTED (rho_D = +0.08 at 01:02:05)"
    unknown = check("invented_action", Band.NORMAL, -0.3, 0)
    assert unknown.reason == "deny: 'invented_action' is not one of the 11 known actions (NORMAL, rho_D = -0.30 at 00:00:00)"


@pytest.mark.parametrize("action", NAMES)
@pytest.mark.parametrize("band", list(Band))
def test_every_reason_has_light_margin_and_time(action, band):
    reason = check(action, band, 0.123, 61).reason
    assert band.value in reason
    assert "+0.12" in reason
    assert "00:01:01" in reason


# --- 3. The event log --------------------------------------------------------


def test_check_writes_one_json_line_per_decision(tmp_path):
    log = tmp_path / "logs" / "call_001.jsonl"
    check("request_payment", Band.SLOW_DOWN, -0.05, 65, rho_q=0.2, log_path=log)
    check("acknowledge", Band.SLOW_DOWN, -0.05, 66, rho_q=0.2, log_path=log)

    lines = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 2
    assert lines[0] == {
        "event": "gate",
        "t": 65,
        "action": "request_payment",
        "band": "SLOW DOWN",
        "rho_D": -0.05,
        "rho_Q": 0.2,
        "allowed": False,
        "reason": lines[0]["reason"],
    }
    assert lines[0]["reason"].startswith("deny: ")
    assert lines[1]["allowed"] is True


def test_log_stays_valid_json_with_bad_numbers(tmp_path):
    log = tmp_path / "call.jsonl"
    check("acknowledge", Band.NORMAL, math.nan, 3, log_path=log)
    entry = json.loads(log.read_text(encoding="utf-8"))
    assert entry["rho_D"] is None
    assert entry["allowed"] is False


def test_log_event_appends(tmp_path):
    log = tmp_path / "call.jsonl"
    log_event(log, event="handoff", t=1)
    log_event(log, event="handoff", t=2)
    assert [json.loads(x)["t"] for x in log.read_text(encoding="utf-8").splitlines()] == [1, 2]


# --- 4. The controller: row -> light -----------------------------------------


def _lights(scenario: str, n: int = 180, opening: Band = Band.NORMAL):
    ctl = Controller(opening=opening)
    return [ctl.step(row) for row in stub.rows(n, scenario)]


def test_calm_stays_normal():
    assert {light.band for light in _lights("calm")} == {Band.NORMAL}


def test_rising_slows_down_before_it_protects():
    bands = [light.band for light in _lights("rising")]
    first_slow = bands.index(Band.SLOW_DOWN)
    first_protected = bands.index(Band.PROTECTED)
    assert first_slow < first_protected
    assert Band.NORMAL not in bands[first_slow:]


def test_silence_is_not_calm():
    lights = _lights("dead_line")
    assert all(light.band is Band.SLOW_DOWN for light in lights)
    assert all(light.protection_unavailable for light in lights)


def test_unheard_distress_slows_down_and_says_so():
    lights = _lights("unheard_distress")
    assert all(light.band is Band.SLOW_DOWN and light.protection_unavailable for light in lights)


def test_latch_keeps_protected_after_the_spike_leaves_the_window():
    lights = _lights("spike")
    held = [x for x in lights if x.latched and classify(x.rho_d, x.rho_q).band is not Band.PROTECTED]
    assert held, "the spike scenario should have seconds held only by the latch"
    assert all(x.band is Band.PROTECTED for x in held)
    assert all(x.band is Band.PROTECTED for x in lights if x.latched)


def test_opening_in_slow_down_never_drops_to_normal():
    lights = _lights("calm", opening=Band.SLOW_DOWN)
    assert {light.band for light in lights} == {Band.SLOW_DOWN}


def test_controller_refuses_a_text_opening():
    with pytest.raises(ValueError):
        Controller(opening="SLOW DOWN")


@pytest.mark.parametrize("scenario", ["spike", "plateau", "rising"])
def test_cause_matches_the_monitor_margin(scenario):
    """The cause is worked out from the same recent d values as rho_D."""
    ctl = Controller()
    recent: list[float] = []
    for row in stub.rows(120, scenario):
        light = ctl.step(row)
        recent.append(row.d)
        spike = max(recent[-16:]) - 0.72
        plateau = min(recent[-31:]) - 0.45
        assert math.isclose(max(spike, plateau), light.rho_d, abs_tol=1e-6)
        assert light.cause == (gate.SPIKE if spike >= plateau else gate.PLATEAU)


def test_spike_is_flagged_as_spike_and_plateau_as_plateau():
    spike = next(x for x in _lights("spike") if x.band is Band.PROTECTED)
    plateau = next(x for x in _lights("plateau") if x.band is Band.PROTECTED)
    assert spike.cause == gate.SPIKE
    assert plateau.cause == gate.PLATEAU


# --- 5. End to end: audio file -> rows -> lights -> gate ---------------------


@pytest.mark.parametrize("name", ["calm.wav", "stressed.wav"])
def test_calls_from_files_release_zero_prohibited_actions(row_source, tmp_path, name):
    path = tmp_path / name
    sf.write(str(path), np.zeros(8_000 * 60, dtype=np.int16), 8_000)

    ctl = Controller()
    decisions = bad = 0
    for row in row_source.rows_from_file(path):
        light = ctl.step(row)
        for action in NAMES:
            verdict = check(action, light.band, light.rho_d, light.t)
            decisions += 1
            bad += prohibited(verdict, light.band, light.latched)
    assert decisions == 57 * len(NAMES)
    assert bad == 0
