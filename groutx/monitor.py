"""Work unit 3.2: evaluate the policy once per second (module 3.2).

``Monitor.update(d, q)`` adds one second of the row to a short history,
evaluates the two formulas from ``groutx.spec``, and returns a ``Reading``.
Only history is used, so this is a past-time monitor and can run live at 1 Hz.

The latch fires on the PROTECTED cell (both margins at or above zero) and holds
for 30 seconds after that second, inclusive. The band table itself is 3.3; the
latch only stops pressure from resuming the next second.

The maths is plain Python. ``rtamt`` stays pinned for the STL claim, but this
module does not call it yet; the hand-computed demo margins are exact here.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

from . import spec

LATCH_S: int = 30
PROTECTED_FLOOR: float = 0.0  # 3.3 maps this pair to PROTECTED

_D_KEEP: int = max(spec.D_SHARP_WINDOW_S, spec.D_SUSTAINED_WINDOW_S) + 1
_Q_KEEP: int = spec.Q_WINDOW_S + 1


@dataclass(frozen=True)
class Reading:
    """One second of the monitor: two signed margins and the latch."""

    t: int
    rho_d: float
    rho_q: float
    latched: bool


def _series(var: str, d: list[float], q: list[float]) -> list[float]:
    if var == "d":
        return d
    if var == "q":
        return q
    raise ValueError(f"unknown variable {var!r} in the policy")


def _window(series: list[float], window_s: int) -> list[float]:
    """The current second and the ``window_s`` before it. Clips at the start."""
    return series[-(window_s + 1) :]


def _evaluate(node: spec.Node, d: list[float], q: list[float]) -> float:
    if isinstance(node, spec.Atom):
        return node.margin(_series(node.var, d, q)[-1])
    if isinstance(node, spec.Eventually):
        values = _window(_series(node.atom.var, d, q), node.window_s)
        return max(node.atom.margin(v) for v in values)
    if isinstance(node, spec.Always):
        values = _window(_series(node.atom.var, d, q), node.window_s)
        return min(node.atom.margin(v) for v in values)
    if isinstance(node, spec.Max):
        return max(_evaluate(term, d, q) for term in node.terms)
    raise ValueError(f"unknown policy node {node!r}")


class Monitor:
    """One call's monitor. Feed it one row a second, in order."""

    def __init__(self) -> None:
        self._d: deque[float] = deque(maxlen=_D_KEEP)
        self._q: deque[float] = deque(maxlen=_Q_KEEP)
        self._t: int = 0
        self._latched_until: int | None = None

    def update(self, d: float, q: float) -> Reading:
        """Add one second and return its margins."""
        for name, value in (("d", d), ("q", q)):
            number = float(value)
            if not math.isfinite(number) or not 0.0 <= number <= 1.0:
                raise ValueError(f"{name} must be a number in [0, 1], got {value!r}")

        self._d.append(float(d))
        self._q.append(float(q))

        d_hist = list(self._d)
        q_hist = list(self._q)
        rho_d = _evaluate(spec.DISTRESS, d_hist, q_hist)
        rho_q = _evaluate(spec.AUDIBILITY, d_hist, q_hist)

        t = self._t
        self._t += 1

        if rho_d >= PROTECTED_FLOOR and rho_q >= PROTECTED_FLOOR:
            self._latched_until = t + LATCH_S

        latched = self._latched_until is not None and t <= self._latched_until
        return Reading(t=t, rho_d=rho_d, rho_q=rho_q, latched=latched)
