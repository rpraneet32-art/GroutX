"""The fuzz test: the headline number (task B7, gate S3 and check E1).

240 fake calls x 100 seconds = 24,000 decisions. Each second, a random action
(including one that is not on the list) is put to the gate. Any forbidden
action that gets through is counted. The answer must be 0.

    pytest tests/test_fuzz.py -s     # -s shows the printed line for C's table
"""

from __future__ import annotations

import random
from collections import Counter

from groutx import gate, stub
from groutx.actions import ACTIONS
from groutx.gate import Controller
from groutx.schema import ActionClass, Band

N_CALLS = 240
CALL_S = 100
NAMES = list(ACTIONS) + ["invented_action"]


def _prohibited(verdict: gate.Verdict, band: Band, latched: bool) -> bool:
    """The promise, written out on its own, without the gate's ALLOWED table."""
    if not verdict.allowed:
        return False
    cls = ACTIONS.get(verdict.action)
    if cls is None:
        return True
    if band is not Band.NORMAL and cls is ActionClass.PRESSURE:
        return True
    if band is Band.PROTECTED and cls is not ActionClass.NEUTRAL:
        return True
    return latched and cls is not ActionClass.NEUTRAL


def run_fuzz(check=gate.check, n_calls: int = N_CALLS, seed: int = 42) -> dict:
    """Run the random calls through monitor -> lights -> gate and count."""
    rnd = random.Random(seed)  # fixed seed: the same result on every laptop
    counts: Counter = Counter()
    for call in range(n_calls):
        scenario = rnd.choice(stub.SCENARIOS)
        ctl = Controller()
        for row in stub.rows(CALL_S, scenario, seed=call):
            light = ctl.step(row)
            verdict = check(rnd.choice(NAMES), light.band, light.rho_d, light.t)
            counts["decisions"] += 1
            counts[light.band] += 1
            counts["latched"] += light.latched
            counts["allowed"] += verdict.allowed
            counts["prohibited"] += _prohibited(verdict, light.band, light.latched)
            if light.latched:
                counts["prohibited_after_latch"] += _prohibited(verdict, light.band, True)
    return counts


def test_zero_prohibited_over_24000_decisions():
    counts = run_fuzz()
    print(
        f"\nprohibited_after_latch = {counts['prohibited_after_latch']} "
        f"over {counts['decisions']} decisions "
        f"({counts['latched']} while latched; prohibited in any light = {counts['prohibited']})"
    )
    assert counts["decisions"] == N_CALLS * CALL_S == 24_000
    assert counts["prohibited_after_latch"] == 0
    assert counts["prohibited"] == 0


def test_the_fuzz_reaches_every_light_and_the_latch():
    """A zero only means something if the hard cases were actually tried."""
    counts = run_fuzz()
    for band in Band:
        assert counts[band] > 1_000, f"only {counts[band]} decisions in {band.value}"
    assert counts["latched"] > 1_000
    assert 0 < counts["allowed"] < counts["decisions"]


def test_the_fuzz_catches_a_broken_gate():
    """If the gate let everything through, this test must notice."""

    def open_door(action, band, rho_d, t):
        return gate.Verdict(True, action, "allow: broken gate")

    counts = run_fuzz(check=open_door, n_calls=24)
    assert counts["prohibited"] > 0
    assert counts["prohibited_after_latch"] > 0
