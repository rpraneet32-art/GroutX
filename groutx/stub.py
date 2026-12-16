"""Fake rows that obey ``groutx.schema`` without a model (task B1, module 0.5).

Tracks B, C and D build against these and never wait for track A. The real
model replaces the stub behind the same method, ``rows_from_file``, so the
swap is one line.

    from groutx.stub import rows
    table = rows(180, "rising")      # 180 rows, three minutes at 1 Hz

Same seed, same rows. No NaN, no value out of range.

Each scenario is built to test one rule:

    scenario          d over the call                 q      tests
    calm              about 0.10                      0.90   NORMAL all call
    rising            0.10 climbing to 0.85           0.90   SLOW DOWN before PROTECTED (E3)
    spike             0.10, one second at 0.90        0.90   "at least once" catches a spike
    plateau           about 0.50                      0.90   "every second" catches a plateau
    dead_line         about 0.10                      0.10   silence is not calm
    unheard_distress  about 0.90                      0.30   SLOW DOWN, protection_unavailable
    random            anything, every second          any    feeds the fuzz test (B7)
"""

from __future__ import annotations

import random
from pathlib import Path

from .consent import check_consent
from .schema import Row, State, row_problems

SCENARIOS: tuple[str, ...] = (
    "calm",
    "rising",
    "spike",
    "plateau",
    "dead_line",
    "unheard_distress",
    "random",
)
DEFAULT_SCENARIO: str = "calm"
# A file name holding one of these words replays the "rising" script; any other
# name replays "calm". The role-play clips labelled needs_human = yes are named
# rp_<speaker>_<lang>_rising_<n>.wav and rp_<speaker>_<lang>_distress_<n>.wav.
# The script is chosen from the NAME only: the sound itself is never read.
RISING_NAME_WORDS: tuple[str, ...] = ("stressed", "distress", "rising")
DEFAULT_SEED: int = 7
NOISE: float = 0.01  # tiny jitter so rows look real
WINDOW_S: int = 4  # one row per 4-second window on a 1-second hop


def _clip(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _d_and_q(scenario: str, i: int, n: int, rng: random.Random) -> tuple[float, float]:
    """The scenario's planned d and q for second i of n, before noise."""
    if scenario == "calm":
        return 0.10, 0.90
    if scenario == "rising":
        share = i / (n - 1) if n > 1 else 0.0  # 0 at the start, 1 at the end
        return 0.10 + 0.75 * share, 0.90
    if scenario == "spike":
        return (0.90 if i == n // 2 else 0.10), 0.90
    if scenario == "plateau":
        return 0.50, 0.90
    if scenario == "dead_line":
        return 0.10, 0.10
    if scenario == "unheard_distress":
        return 0.90, 0.30
    if scenario == "random":
        return rng.random(), rng.random()
    raise ValueError(f"unknown scenario {scenario!r}; choose one of {SCENARIOS}")


def rows(n: int, scenario: str = DEFAULT_SCENARIO, seed: int = DEFAULT_SEED) -> list[Row]:
    """Return ``n`` rows for one scenario, one per second, starting at t = 0."""
    if n < 0:
        raise ValueError("n must be 0 or more")
    if scenario not in SCENARIOS:
        raise ValueError(f"unknown scenario {scenario!r}; choose one of {SCENARIOS}")

    rng = random.Random(seed)
    out: list[Row] = []
    for i in range(n):
        d, q = _d_and_q(scenario, i, n, rng)
        d = _clip(d + rng.uniform(-NOISE, NOISE), 0.0, 1.0)
        q = _clip(q + rng.uniform(-NOISE, NOISE), 0.0, 1.0)
        # The other columns follow d, so they move together like a real voice.
        row = Row(
            t=float(i),
            arousal=round(_clip(0.2 + 0.5 * d, -1.0, 1.0), 6),
            valence=round(_clip(0.3 - d, -1.0, 1.0), 6),
            state=int(State.DISTRESSED if d >= 0.6 else State.NEUTRAL),
            d=round(d, 6),
            q=round(q, 6),
            u=0.2,
            r=0.5,
        )
        problems = row_problems(row)
        if problems:  # the stub never hands out a bad row
            raise ValueError(f"stub made a bad row at t={row.t}: {problems}")
        out.append(row)
    return out


def state_probs(
    n: int, scenario: str = DEFAULT_SCENARIO, seed: int = DEFAULT_SEED
) -> dict[float, tuple[float, ...]]:
    """Side table: five state probabilities per second, keyed by t, summing to 1.

    A side table is allowed. A ninth column is not.
    """
    table: dict[float, tuple[float, ...]] = {}
    for row in rows(n, scenario, seed):
        probs = [0.3 / (len(State) - 1)] * len(State)
        probs[row.state] = 0.7
        table[row.t] = tuple(probs)
    return table


def scenario_for_name(path: str | Path) -> str:
    """The stub script for a file: "rising" if its name holds a RISING_NAME_WORDS word."""
    name = Path(path).name.lower()
    return "rising" if any(word in name for word in RISING_NAME_WORDS) else "calm"


class StubRows:
    """Same method as the real model (A's ``RealRows``), so swapping is one line."""

    def __init__(
        self,
        scenario: str | None = None,
        seed: int = DEFAULT_SEED,
        consent_response: str = "CONFIRMED",
    ) -> None:
        if scenario is not None and scenario not in SCENARIOS:
            raise ValueError(f"unknown scenario {scenario!r}; choose one of {SCENARIOS}")
        self.scenario = scenario
        self.seed = seed
        self.consent_response = consent_response

    def rows_from_file(self, path: str | Path) -> list[Row]:
        """One row per 4 s window on a 1 s hop: 1 + seconds - 4 rows (177 for 180 s)."""
        import soundfile  # imported here so `import groutx.stub` needs no audio library

        if not check_consent(self.consent_response):
            return []
        seconds = int(soundfile.info(str(path)).duration)
        n = max(1 + seconds - WINDOW_S, 0)
        scenario = self.scenario or scenario_for_name(path)
        return rows(n, scenario, self.seed)
