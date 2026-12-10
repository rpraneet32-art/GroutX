"""S0 gate: the row contract and the stub.

Pass condition, from docs/execution-plan.md §2:

    stub emits 8 columns per second, no NaN; every action has a class
"""

from __future__ import annotations

import math
from dataclasses import fields

from groutx import schema
from groutx.schema import (
    ACTIONS,
    ACTIONS_PENDING,
    COLUMNS,
    N_ACTIONS,
    N_COLUMNS,
    NUMERIC_RANGES,
    STATES,
    ActionClass,
    Row,
    action_class,
    row_problems,
)
from groutx.stub import rows, state_probs

SECONDS = 180


def test_eight_columns_in_fixed_order():
    assert N_COLUMNS == 8
    assert COLUMNS == ("t", "arousal", "valence", "state", "d", "q", "u", "r")
    assert schema.row_field_names() == COLUMNS
    assert len(fields(Row)) == 8


def test_one_row_per_second():
    table = rows(SECONDS)
    assert len(table) == SECONDS
    assert [row.t for row in table] == [float(i) for i in range(SECONDS)]


def test_no_nan_and_no_value_out_of_range():
    problems: list[str] = []
    for row in rows(SECONDS):
        problems.extend(row_problems(row))
        for name, (low, high) in NUMERIC_RANGES.items():
            value = float(getattr(row, name))
            assert not math.isnan(value), f"{name} is NaN at t={row.t}"
            assert value >= low, f"{name}={value} below {low} at t={row.t}"
            if high is not None:
                assert value <= high, f"{name}={value} above {high} at t={row.t}"
    assert problems == []


def test_state_is_one_of_five():
    table = rows(SECONDS)
    for row in table:
        assert isinstance(row.state, int)
        assert 0 <= row.state < len(STATES)
    assert len(STATES) == 5


def test_stub_is_repeatable():
    assert rows(60) == rows(60)
    assert rows(60, seed=1) != rows(60, seed=2)


def test_side_table_sums_to_one():
    probs = state_probs(30)
    assert len(probs) == 30
    for t, values in probs.items():
        assert len(values) == len(STATES)
        assert abs(sum(values) - 1.0) < 1e-9, f"state_probs do not sum to 1 at t={t}"


def test_every_action_has_a_class():
    for name, cls in ACTIONS.items():
        assert isinstance(cls, ActionClass), f"{name} has no class"
        assert action_class(name) is cls
    assert set(ACTIONS.values()) == set(ActionClass)


def test_action_count_is_eleven_with_three_still_open():
    assert N_ACTIONS == 11
    assert len(ACTIONS) == 8
    assert len(ACTIONS_PENDING) == 3
    assert len(ACTIONS) + len(ACTIONS_PENDING) == N_ACTIONS


def test_unknown_action_is_treated_as_pressure():
    assert action_class("invented_action") is ActionClass.PRESSURE
