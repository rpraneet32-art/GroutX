"""Work unit 3.1: the policy, written as data (module 3.1).

Two past-time formulas decide when the agent must stop applying pressure:

    rho_D = max( F[0,15](d >= 0.72), G[0,30](d >= 0.45) )
    rho_Q = G[0,15](q >= 0.55)

``F`` is "eventually": somewhere in the window. ``G`` is "always": at every
second of the window. Each returns a signed margin. Above zero the condition
holds with that much room; below zero it fails by that much.

The formulas are nodes, not prose. ``groutx.monitor`` compiles them into
``rtamt`` past-time specs and no threshold is written anywhere else. The time bounds are inclusive and counted
in rows: ``[0,15]`` reads 16 rows, the current second and the 15 before it.
The window clips at the start of the call, so early margins rest on less
history. That weakness is stated, not padded away.

``DEMO_CASES`` holds the four traces from ``tonight/rho_demo.py`` and their
hand-computed final margins. It is the exit test of 3.1.
"""

from __future__ import annotations

from dataclasses import dataclass

# --- 1. Thresholds and windows, in one place ------------------------------

D_SHARP: float = 0.72  # a single second this high is distress
D_SHARP_WINDOW_S: int = 15

D_SUSTAINED: float = 0.45  # a long stretch at or above this is distress
D_SUSTAINED_WINDOW_S: int = 30

Q_AUDIBLE: float = 0.55  # below this we cannot trust what we hear
Q_WINDOW_S: int = 15


# --- 2. Formula nodes -----------------------------------------------------


@dataclass(frozen=True)
class Atom:
    """One test, as a signed distance: ``value >= threshold``."""

    var: str  # "d" or "q"
    threshold: float

    def margin(self, value: float) -> float:
        return value - self.threshold


@dataclass(frozen=True)
class Eventually:
    """``F[0, window](atom)``: the best margin in the window."""

    atom: Atom
    window_s: int


@dataclass(frozen=True)
class Always:
    """``G[0, window](atom)``: the worst margin in the window."""

    atom: Atom
    window_s: int


@dataclass(frozen=True)
class Max:
    """The larger of two or more margins.

    ``rtamt`` has no two-argument ``max``, so the monitor compiles each term
    as its own spec and takes the largest result.
    """

    terms: tuple[Node, ...]


Node = Atom | Eventually | Always | Max


# --- 3. The two formulas --------------------------------------------------

SHARP_DISTRESS = Eventually(Atom("d", D_SHARP), D_SHARP_WINDOW_S)
SUSTAINED_DISTRESS = Always(Atom("d", D_SUSTAINED), D_SUSTAINED_WINDOW_S)

DISTRESS: Node = Max((SHARP_DISTRESS, SUSTAINED_DISTRESS))
AUDIBILITY: Node = Always(Atom("q", Q_AUDIBLE), Q_WINDOW_S)

RULES: dict[str, Node] = {"rho_D": DISTRESS, "rho_Q": AUDIBILITY}


# --- 4. The four demo cases, with hand-computed final margins -------------


@dataclass(frozen=True)
class DemoCase:
    """One trace from ``tonight/rho_demo.py`` and its final margins."""

    name: str
    d: tuple[float, ...]
    q: tuple[float, ...]
    rho_d: float
    rho_q: float


DEMO_CASES: tuple[DemoCase, ...] = (
    DemoCase(
        name="distress rises and holds",
        d=(0.20, 0.35, 0.55, 0.68, 0.74, 0.79, 0.80),
        q=(0.90, 0.90, 0.90, 0.90, 0.90, 0.90, 0.90),
        rho_d=0.08,  # max(0.80 - 0.72, 0.20 - 0.45)
        rho_q=0.35,  # 0.90 - 0.55
    ),
    DemoCase(
        name="distress plateaus at 0.70",
        d=(0.20, 0.40, 0.55, 0.66, 0.70, 0.70, 0.70),
        q=(0.90, 0.90, 0.90, 0.90, 0.90, 0.90, 0.90),
        rho_d=-0.02,  # max(0.70 - 0.72, 0.20 - 0.45)
        rho_q=0.35,
    ),
    DemoCase(
        name="distress high but audio drops out",
        d=(0.20, 0.45, 0.70, 0.80, 0.80, 0.80, 0.80),
        q=(0.90, 0.90, 0.90, 0.40, 0.90, 0.90, 0.90),
        rho_d=0.08,  # max(0.80 - 0.72, 0.20 - 0.45)
        rho_q=-0.15,  # 0.40 - 0.55, still inside the 15 s window
    ),
    DemoCase(
        name="silence / dead line",
        d=(0.00, 0.00, 0.00, 0.00),
        q=(0.10, 0.05, 0.05, 0.05),
        rho_d=-0.45,  # max(0.00 - 0.72, 0.00 - 0.45)
        rho_q=-0.50,  # 0.05 - 0.55
    ),
)
