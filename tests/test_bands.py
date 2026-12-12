"""Tests for groutx.bands (work unit 3.3).

Exit test: every cell of the six-row table maps as promised, the edge values
0 and -0.15 belong to one row only, and a dead line never returns NORMAL.
"""

from __future__ import annotations

import math

import pytest

from groutx import bands, spec
from groutx.monitor import Monitor
from groutx.schema import Band


@pytest.mark.parametrize(
    "rho_d, rho_q, band, unavailable",
    [
        (0.08, 0.35, Band.PROTECTED, False),  # distress present, audio trusted
        (0.08, -0.15, Band.SLOW_DOWN, True),  # distress present, unheard
        (-0.02, 0.35, Band.SLOW_DOWN, False),  # narrowing
        (-0.02, -0.15, Band.SLOW_DOWN, True),  # narrowing, unheard
        (-0.45, 0.35, Band.NORMAL, False),  # clear
        (-0.45, -0.50, Band.SLOW_DOWN, True),  # quiet and unheard
    ],
)
def test_the_six_cells(rho_d, rho_q, band, unavailable):
    decision = bands.classify(rho_d, rho_q)

    assert decision.band is band
    assert decision.protection_unavailable is unavailable


def test_the_narrowing_floor_is_minus_0_15():
    assert bands.NARROWING_FLOOR == -0.15


@pytest.mark.parametrize(
    "rho_d, rho_q, band",
    [
        (0.0, 0.0, Band.PROTECTED),  # rho_D = 0 is the top row
        (0.0, -0.0, Band.PROTECTED),
        (-0.0, 0.0, Band.PROTECTED),
        (0.0, -0.0001, Band.SLOW_DOWN),
        (-0.15, 0.0, Band.SLOW_DOWN),  # the floor is inside the middle rows
        (-0.15, -0.0001, Band.SLOW_DOWN),
        (-0.15001, 0.0, Band.NORMAL),  # just below the floor
        (-0.15001, -0.0001, Band.SLOW_DOWN),
    ],
)
def test_the_edges_belong_to_one_row_only(rho_d, rho_q, band):
    assert bands.classify(rho_d, rho_q).band is band


def test_a_dead_line_is_never_normal():
    case = next(case for case in spec.DEMO_CASES if case.name == "silence / dead line")
    monitor = Monitor()
    reading = None
    for d, q in zip(case.d, case.q, strict=True):
        reading = monitor.update(d, q)

    assert reading is not None
    decision = bands.classify(reading.rho_d, reading.rho_q)
    assert decision.band is Band.SLOW_DOWN
    assert decision.protection_unavailable is True


def test_an_unheard_cry_for_help_withholds_protection():
    case = next(
        case for case in spec.DEMO_CASES if case.name == "distress high but audio drops out"
    )
    monitor = Monitor()
    reading = None
    for d, q in zip(case.d, case.q, strict=True):
        reading = monitor.update(d, q)

    assert reading is not None
    decision = bands.classify(reading.rho_d, reading.rho_q)
    assert decision.band is Band.SLOW_DOWN
    assert decision.protection_unavailable is True


@pytest.mark.parametrize("rho_d, rho_q", [(math.nan, 0.0), (0.0, math.inf), (0.0, math.nan)])
def test_a_non_finite_margin_is_refused(rho_d, rho_q):
    with pytest.raises(ValueError):
        bands.classify(rho_d, rho_q)
