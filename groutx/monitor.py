"""Work unit 3.2: evaluate the policy once per second (module 3.2).

``Monitor.update(d, q)`` adds one second of the row, evaluates the two
past-time formulas from ``groutx.spec`` with ``rtamt``, and returns a
``Reading``. Only history is used, so the monitor can run live at 1 Hz.

Each term is compiled once into an ``rtamt`` past-time specification with
``parse()`` and ``pastify()``. ``rtamt``'s grammar has no two-argument ``max``,
so the two terms of ``rho_D`` are compiled as separate specs and the monitor
takes the larger margin. That is what ``max`` means, and the thresholds and
windows still live only in ``groutx.spec``.

The latch fires on the PROTECTED cell (both margins at or above zero) and holds
for 30 seconds after the last firing second. The band table itself is 3.3; the
latch only stops pressure from resuming the next second.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import rtamt

from . import spec

LATCH_S: int = 30
PROTECTED_FLOOR: float = 0.0  # 3.3 maps this pair to PROTECTED


@dataclass(frozen=True)
class Reading:
    """One second of the monitor: two signed margins and the latch."""

    t: int
    rho_d: float
    rho_q: float
    latched: bool


def _node_text(node: spec.Node) -> str:
    """Render one spec node as an rtamt past-time expression."""
    if isinstance(node, spec.Atom):
        return f"{node.var} >= {node.threshold}"
    if isinstance(node, spec.Eventually):
        return f"eventually[0:{node.window_s}]({_node_text(node.atom)})"
    if isinstance(node, spec.Always):
        return f"always[0:{node.window_s}]({_node_text(node.atom)})"
    raise ValueError("a Max node is evaluated term by term, not as text")


def _variables(node: spec.Node) -> set[str]:
    if isinstance(node, spec.Atom):
        return {node.var}
    if isinstance(node, (spec.Eventually, spec.Always)):
        return _variables(node.atom)
    raise ValueError("a Max node is evaluated term by term, not as text")


def _terms(node: spec.Node) -> tuple[spec.Node, ...]:
    if isinstance(node, spec.Max):
        return node.terms
    return (node,)


def _compile(node: spec.Node) -> Any:
    """One rtamt spec, compiled for past-time evaluation."""
    variables = _variables(node)
    if len(variables) != 1:
        raise ValueError(f"one rtamt spec watches one variable, got {variables}")
    var = variables.pop()

    stl = rtamt.StlDiscreteTimeSpecification()
    stl.declare_var(var, "float")
    stl.spec = _node_text(node)
    stl.parse()
    stl.pastify()  # bounded future operators become past-time windows
    return stl


class Monitor:
    """One call's monitor. Feed it one row a second, in order."""

    def __init__(self) -> None:
        self._d_specs = [_compile(term) for term in _terms(spec.DISTRESS)]
        self._q_specs = [_compile(term) for term in _terms(spec.AUDIBILITY)]
        self._t: int = 0
        self._latched_until: int | None = None

    def update(self, d: float, q: float) -> Reading:
        """Add one second and return its margins."""
        for name, value in (("d", d), ("q", q)):
            number = float(value)
            if not math.isfinite(number) or not 0.0 <= number <= 1.0:
                raise ValueError(f"{name} must be a number in [0, 1], got {value!r}")

        t = self._t
        self._t += 1

        rho_d = max(stl.update(t, [["d", float(d)]]) for stl in self._d_specs)
        rho_q = max(stl.update(t, [["q", float(q)]]) for stl in self._q_specs)

        if rho_d >= PROTECTED_FLOOR and rho_q >= PROTECTED_FLOOR:
            self._latched_until = t + LATCH_S

        latched = self._latched_until is not None and t <= self._latched_until
        return Reading(t=t, rho_d=rho_d, rho_q=rho_q, latched=latched)
