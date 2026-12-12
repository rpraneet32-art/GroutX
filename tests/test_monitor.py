"""Tests for groutx.monitor (work unit 3.2).

Exit test: known traces give known margins, and one update stays under 500 ms
at the 95th percentile.
"""

from __future__ import annotations

import math
import random
import time

import pytest

from groutx.monitor import LATCH_S, Monitor


def _readings(d_values, q_values):
    monitor = Monitor()
    return [monitor.update(d, q) for d, q in zip(d_values, q_values, strict=True)]


def test_a_known_trace_gives_known_margins():
    # t=2: spike term max(-0.52, -0.22, 0.18) = 0.18;
    #      sustained term min(-0.25, 0.05, 0.45) = -0.25.
    #      audibility term min(0.35, -0.15, 0.35) = -0.15.
    readings = _readings([0.20, 0.50, 0.90], [0.90, 0.40, 0.90])

    assert [r.t for r in readings] == [0, 1, 2]
    assert readings[-1].rho_d == pytest.approx(0.18)
    assert readings[-1].rho_q == pytest.approx(-0.15)
    assert readings[-1].latched is False


def test_the_first_second_uses_only_what_it_has():
    reading = Monitor().update(0.0, 0.90)

    # The window clips: no future seconds are invented.
    assert reading.rho_d == pytest.approx(-0.45)  # max(-0.72, -0.45)
    assert reading.rho_q == pytest.approx(0.35)


def test_a_quiet_line_does_not_latch():
    readings = _readings([0.10] * 5, [0.90] * 5)

    assert readings[-1].rho_d == pytest.approx(-0.35)
    assert all(r.latched is False for r in readings)


def test_the_sharp_window_forgets_a_16_second_old_spike():
    monitor = Monitor()
    monitor.update(0.90, 0.90)  # t=0
    readings = [monitor.update(0.0, 0.90) for _ in range(16)]  # t=1..16
    at = {reading.t: reading for reading in readings}

    assert at[15].rho_d == pytest.approx(0.18)  # spike still inside [0,15]
    assert at[16].rho_d == pytest.approx(-0.45)  # spike has left the sharp window


def test_the_audibility_window_forgets_a_16_second_old_dropout():
    monitor = Monitor()
    monitor.update(0.10, 0.40)  # t=0
    readings = [monitor.update(0.10, 0.90) for _ in range(16)]
    at = {reading.t: reading for reading in readings}

    assert at[15].rho_q == pytest.approx(-0.15)
    assert at[16].rho_q == pytest.approx(0.35)


def test_the_latch_holds_30_seconds_after_the_last_fire():
    monitor = Monitor()
    first = monitor.update(0.80, 0.90)
    assert first.latched is True

    # The spike stays inside F[0,15], so the PROTECTED cell fires at t=0..15.
    # The latch keeps the permission until t=15+30=45, then clears.
    last_fire = 15
    readings = [monitor.update(0.0, 0.90) for _ in range(last_fire + LATCH_S + 1)]
    at = {reading.t: reading for reading in readings}

    assert at[last_fire + LATCH_S].latched is True
    assert at[last_fire + LATCH_S + 1].latched is False


@pytest.mark.parametrize("d, q", [(math.nan, 0.9), (0.9, math.inf), (1.5, 0.9), (0.1, -0.1)])
def test_a_value_outside_the_contract_is_refused(d, q):
    with pytest.raises(ValueError):
        Monitor().update(d, q)


def test_one_update_is_under_500_ms_at_p95():
    monitor = Monitor()
    rng = random.Random(3)
    times = []
    for _ in range(1000):
        start = time.perf_counter()
        monitor.update(rng.random(), rng.random())
        times.append(time.perf_counter() - start)

    times.sort()
    p95 = times[int(0.95 * len(times)) - 1]
    assert p95 < 0.500, f"p95 update takes {p95 * 1000:.3f} ms"
