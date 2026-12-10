"""GroutX row contract.

One row per second. Eight columns, in this order, always:

    t, arousal, valence, state, d, q, u, r

This file is the frozen interface. A change to a column name or a range is a
contract change: write it in ``report/threats.md``, tell all four tracks, and
re-run the E1 test.

A new feature may add a side table. It may not add a column to the row.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, fields
from enum import Enum, IntEnum

# --- 1. The eight columns -------------------------------------------------

COLUMNS: tuple[str, ...] = (
    "t",
    "arousal",
    "valence",
    "state",
    "d",
    "q",
    "u",
    "r",
)
N_COLUMNS: int = 8

# Numeric ranges. ``None`` as the top value means "no upper limit".
# ``state`` is an integer code and is checked against the State enum instead.
NUMERIC_RANGES: dict[str, tuple[float, float | None]] = {
    "t": (0.0, None),
    "arousal": (-1.0, 1.0),
    "valence": (-1.0, 1.0),
    "d": (0.0, 1.0),
    "q": (0.0, 1.0),
    "u": (0.0, 1.0),
    "r": (0.0, 1.0),
}


class State(IntEnum):
    """The five states. One column, five values. Not five numbers."""

    DISTRESSED = 0
    RESIGNED = 1
    ANXIOUS = 2
    COOPERATIVE = 3
    NEUTRAL = 4


STATES: tuple[State, ...] = tuple(State)
N_STATES: int = len(STATES)


class Band(Enum):
    """The three band names. Round 1 names three, so three stay."""

    NORMAL = "NORMAL"
    SLOW_DOWN = "SLOW DOWN"
    PROTECTED = "PROTECTED"


BANDS: tuple[Band, ...] = (Band.NORMAL, Band.SLOW_DOWN, Band.PROTECTED)


# --- 2. The row -----------------------------------------------------------


@dataclass(frozen=True)
class Row:
    """One second of a call. Field order is the column order."""

    t: float
    arousal: float
    valence: float
    state: int
    d: float
    q: float
    u: float
    r: float

    def as_tuple(self) -> tuple[float, ...]:
        return (
            self.t,
            self.arousal,
            self.valence,
            float(self.state),
            self.d,
            self.q,
            self.u,
            self.r,
        )

    def as_dict(self) -> dict[str, float]:
        return asdict(self)


def row_problems(row: Row) -> list[str]:
    """Return every way this row breaks the contract. Empty list means clean."""
    problems: list[str] = []

    for name in COLUMNS:
        if not hasattr(row, name):
            problems.append(f"missing column {name!r}")
    if problems:
        return problems

    for name, (low, high) in NUMERIC_RANGES.items():
        value = getattr(row, name)
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            problems.append(f"{name} is not a number: {value!r}")
            continue
        if math.isnan(float(value)):
            problems.append(f"{name} is NaN")
            continue
        if math.isinf(float(value)):
            problems.append(f"{name} is infinite")
            continue
        if float(value) < low:
            problems.append(f"{name}={value} is below {low}")
        if high is not None and float(value) > high:
            problems.append(f"{name}={value} is above {high}")

    if isinstance(row.state, bool) or not isinstance(row.state, int):
        problems.append(f"state is not an int: {row.state!r}")
    elif not 0 <= row.state < N_STATES:
        problems.append(f"state={row.state} is not one of 0..{N_STATES - 1}")

    return problems


def row_field_names() -> tuple[str, ...]:
    return tuple(f.name for f in fields(Row))


# --- 3. The action table --------------------------------------------------

# 11 actions in 3 classes. Eight are named below. Three are still open:
# the name goes in before stage S3 (the gate), and nothing else changes.


class ActionClass(Enum):
    PRESSURE = "pressure"
    NEUTRAL = "neutral"
    REMEDY = "remedy"


N_ACTIONS: int = 11

ACTIONS: dict[str, ActionClass] = {
    # pressure: moves money or threat
    "request_payment": ActionClass.PRESSURE,
    "state_consequence": ActionClass.PRESSURE,
    "written_demand": ActionClass.PRESSURE,
    # neutral: moves nothing
    "acknowledge": ActionClass.NEUTRAL,
    "transfer_to_human": ActionClass.NEUTRAL,
    "end_call": ActionClass.NEUTRAL,
    # remedy: gives relief
    "offer_restructuring": ActionClass.REMEDY,
    "accept_partial_payment": ActionClass.REMEDY,
}

# Placeholders for the three actions that were never written down.
# TODO(3.5): name these before S3. Each one keeps the safe class until then.
ACTIONS_PENDING: tuple[str, ...] = (
    "todo_action_09",
    "todo_action_10",
    "todo_action_11",
)


def action_class(name: str) -> ActionClass:
    """Class of one action. An unknown name is PRESSURE, the safe direction."""
    return ACTIONS.get(name, ActionClass.PRESSURE)
