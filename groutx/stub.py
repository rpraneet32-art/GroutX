"""Deterministic stub rows.

The stub produces rows that obey ``groutx.schema`` without a model. Tracks B,
C and D build against this and never wait for track A. The real model replaces
the stub behind the same function names, so nothing downstream changes.

    from groutx.stub import rows
    table = rows(180)          # 180 rows, three minutes at 1 Hz

Same seed, same rows. No NaN, no value out of range.
"""

from __future__ import annotations

import math
import random

from .schema import N_STATES, Row, State

DEFAULT_SEED: int = 7


def _state_for(d: float) -> State:
    if d >= 0.66:
        return State.DISTRESSED
    if d >= 0.50:
        return State.RESIGNED
    if d >= 0.34:
        return State.ANXIOUS
    if d >= 0.18:
        return State.NEUTRAL
    return State.COOPERATIVE


def _clip(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def rows(n: int, seed: int = DEFAULT_SEED) -> list[Row]:
    """Return ``n`` rows, one per second, starting at t = 0."""
    if n < 0:
        raise ValueError("n must be 0 or more")

    rng = random.Random(seed)
    out: list[Row] = []
    pressure = 0.2

    for i in range(n):
        # slow drift, plus a gentle wave, so a band can change during the call
        pressure = _clip(
            pressure + rng.uniform(-0.03, 0.025) + 0.01 * math.sin(i / 12.0),
            0.0,
            1.0,
        )
        d = round(pressure, 6)
        out.append(
            Row(
                t=float(i),
                arousal=round(_clip(-0.2 + 1.4 * pressure + rng.uniform(-0.05, 0.05), -1.0, 1.0), 6),
                valence=round(_clip(0.3 - 1.2 * pressure + rng.uniform(-0.05, 0.05), -1.0, 1.0), 6),
                state=int(_state_for(pressure)),
                d=d,
                q=round(_clip(0.85 + rng.uniform(-0.10, 0.10), 0.0, 1.0), 6),
                u=round(rng.random(), 6),
                r=round(rng.random(), 6),
            )
        )
    return out


def state_probs(n: int, seed: int = DEFAULT_SEED) -> dict[float, tuple[float, ...]]:
    """Side table: five state probabilities per second, summing to 1.

    A side table is allowed. A ninth column is not.
    """
    table: dict[float, tuple[float, ...]] = {}
    for row in rows(n, seed=seed):
        rest = 0.3 / (N_STATES - 1)
        probs = [rest] * N_STATES
        probs[row.state] = 0.7
        table[row.t] = tuple(probs)
    return table
