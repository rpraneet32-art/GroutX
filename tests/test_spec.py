"""Tests for groutx.spec (work unit 3.1).

Exit test: the formulas are data, the thresholds are in one place, and the
four demo cases give their hand-computed margins.
"""

from __future__ import annotations

import pytest

from groutx import spec
from groutx.monitor import Monitor


def test_the_thresholds_are_the_plan_values():
    assert (spec.D_SHARP, spec.D_SHARP_WINDOW_S) == (0.72, 15)
    assert (spec.D_SUSTAINED, spec.D_SUSTAINED_WINDOW_S) == (0.45, 30)
    assert (spec.Q_AUDIBLE, spec.Q_WINDOW_S) == (0.55, 15)


def test_the_two_formulas_are_stored_as_data():
    assert spec.DISTRESS == spec.Max(
        (
            spec.Eventually(spec.Atom("d", 0.72), 15),
            spec.Always(spec.Atom("d", 0.45), 30),
        )
    )
    assert spec.AUDIBILITY == spec.Always(spec.Atom("q", 0.55), 15)
    assert spec.RULES == {"rho_D": spec.DISTRESS, "rho_Q": spec.AUDIBILITY}


def _atoms(node: spec.Node) -> list[spec.Atom]:
    if isinstance(node, spec.Atom):
        return [node]
    if isinstance(node, (spec.Eventually, spec.Always)):
        return [node.atom]
    if isinstance(node, spec.Max):
        return [atom for term in node.terms for atom in _atoms(term)]
    raise AssertionError(f"unknown node {node!r}")


def test_every_threshold_is_a_named_constant():
    named = {spec.D_SHARP, spec.D_SUSTAINED, spec.Q_AUDIBLE}
    for rule in spec.RULES.values():
        for atom in _atoms(rule):
            assert atom.threshold in named, f"{atom.threshold} is not a named constant"
            assert atom.var in {"d", "q"}


def test_four_demo_cases():
    assert len(spec.DEMO_CASES) == 4
    assert [case.name for case in spec.DEMO_CASES] == [
        "distress rises and holds",
        "distress plateaus at 0.70",
        "distress high but audio drops out",
        "silence / dead line",
    ]
    for case in spec.DEMO_CASES:
        assert len(case.d) == len(case.q) > 0


@pytest.mark.parametrize("case", spec.DEMO_CASES, ids=lambda case: case.name)
def test_the_four_demo_cases_give_hand_computed_margins(case):
    monitor = Monitor()
    reading = None
    for d, q in zip(case.d, case.q, strict=True):
        reading = monitor.update(d, q)

    assert reading is not None
    assert reading.rho_d == pytest.approx(case.rho_d, abs=1e-9)
    assert reading.rho_q == pytest.approx(case.rho_q, abs=1e-9)
