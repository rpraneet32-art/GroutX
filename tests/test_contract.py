"""Gate S0: the row contract, the stub and the action table (tasks B1, B2).

Pass condition, from execution-plan.md section 2:

    stub emits 8 columns per second, no NaN; every action has a class
"""

from __future__ import annotations

import math
from dataclasses import fields, replace
from statistics import mean

import numpy as np
import pytest
import soundfile as sf

from groutx import actions, stub
from groutx.schema import COLUMNS, NUMERIC_RANGES, ActionClass, Band, Row, State, row_problems
from groutx.stub import SCENARIOS, StubRows, rows, scenario_for_name, state_probs

SECONDS = 180


def _good_row() -> Row:
    return Row(t=0.0, arousal=0.0, valence=0.0, state=4, d=0.1, q=0.9, u=0.2, r=0.5)


def _assert_clean(row: Row) -> None:
    assert row_problems(row) == [], f"bad row at t={row.t}: {row_problems(row)}"


def _write_silence(path, seconds: float, sr: int = 8_000) -> None:
    sf.write(str(path), np.zeros(int(seconds * sr), dtype=np.int16), sr)


# --- B1: the eight columns ------------------------------------------------


def test_eight_columns_in_fixed_order():
    assert COLUMNS == ("t", "arousal", "valence", "state", "d", "q", "u", "r")
    assert tuple(f.name for f in fields(Row)) == COLUMNS


def test_ranges_cover_every_number_column():
    assert set(NUMERIC_RANGES) == set(COLUMNS) - {"state"}
    assert NUMERIC_RANGES["t"] == (0.0, None)  # no upper limit
    assert NUMERIC_RANGES["arousal"] == NUMERIC_RANGES["valence"] == (-1.0, 1.0)
    for name in ("d", "q", "u", "r"):
        assert NUMERIC_RANGES[name] == (0.0, 1.0)


def test_five_states_coded_0_to_4():
    assert [(s.name, s.value) for s in State] == [
        ("DISTRESSED", 0),
        ("RESIGNED", 1),
        ("ANXIOUS", 2),
        ("COOPERATIVE", 3),
        ("NEUTRAL", 4),
    ]


def test_three_bands_with_exact_names():
    assert [b.value for b in Band] == ["NORMAL", "SLOW DOWN", "PROTECTED"]
    assert Band.SLOW_DOWN.value == "SLOW DOWN"
    assert Band.SLOW_DOWN != "SLOW DOWN"  # plain Enum: compare .value, not the member


# --- B1: row_problems() -------------------------------------------------------


def test_good_row_has_no_problems():
    assert row_problems(_good_row()) == []


def test_range_edges_are_allowed():
    _assert_clean(replace(_good_row(), arousal=-1.0, valence=1.0, d=0.0, q=1.0, u=0.0, r=1.0))


@pytest.mark.parametrize(
    "change",
    [
        {"d": math.nan},
        {"q": math.inf},
        {"arousal": 1.01},
        {"valence": -1.01},
        {"d": -0.01},
        {"r": 1.5},
        {"t": -1.0},
        {"state": 5},
        {"state": -1},
        {"state": 2.0},
        {"state": True},
        {"u": "0.5"},
    ],
    ids=str,
)
def test_bad_row_is_rejected(change):
    assert row_problems(replace(_good_row(), **change)) != []


def test_row_problems_lists_every_problem():
    problems = row_problems(replace(_good_row(), d=2.0, q=-1.0))
    assert problems == ["d=2.0 is above 1.0", "q=-1.0 is below 0.0"]


# --- B1: the stub ---------------------------------------------------------


def test_stub_gives_180_rows_one_per_second():
    table = rows(SECONDS)
    assert len(table) == SECONDS
    assert [row.t for row in table] == [float(i) for i in range(SECONDS)]


def test_seven_scenarios():
    assert SCENARIOS == (
        "calm",
        "rising",
        "spike",
        "plateau",
        "dead_line",
        "unheard_distress",
        "random",
    )


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_every_scenario_gives_valid_rows(scenario):
    table = rows(SECONDS, scenario)
    assert len(table) == SECONDS
    for row in table:
        _assert_clean(row)


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_short_calls_work(scenario):
    assert rows(0, scenario) == []
    assert len(rows(1, scenario)) == 1


def test_calm():
    table = rows(SECONDS, "calm")
    assert all(abs(r.d - 0.10) <= 0.011 and abs(r.q - 0.90) <= 0.011 for r in table)


def test_rising_climbs_from_low_to_high():
    d = [r.d for r in rows(SECONDS, "rising")]
    assert abs(d[0] - 0.10) <= 0.011
    assert abs(d[-1] - 0.85) <= 0.011
    assert mean(d[-30:]) > mean(d[:30]) + 0.5


def test_spike_is_one_second_high_in_the_middle():
    table = rows(SECONDS, "spike")
    high = [r.t for r in table if r.d > 0.5]
    assert high == [float(SECONDS // 2)]
    assert abs(table[SECONDS // 2].d - 0.90) <= 0.011


def test_plateau():
    assert all(abs(r.d - 0.50) <= 0.011 for r in rows(SECONDS, "plateau"))


def test_dead_line_is_quiet_and_unheard():
    table = rows(SECONDS, "dead_line")
    assert all(abs(r.d - 0.10) <= 0.011 and abs(r.q - 0.10) <= 0.011 for r in table)


def test_unheard_distress():
    table = rows(SECONDS, "unheard_distress")
    assert all(abs(r.d - 0.90) <= 0.011 and abs(r.q - 0.30) <= 0.011 for r in table)


def test_random_covers_the_whole_range():
    table = rows(SECONDS, "random")
    assert min(r.d for r in table) < 0.1 and max(r.d for r in table) > 0.9
    assert min(r.q for r in table) < 0.1 and max(r.q for r in table) > 0.9


def test_state_follows_d():
    for row in rows(SECONDS, "rising"):
        expected = State.DISTRESSED if row.d >= 0.6 else State.NEUTRAL
        assert row.state == expected


def test_same_seed_same_rows():
    assert rows(60, "random", seed=1) == rows(60, "random", seed=1)
    assert rows(60, "random", seed=1) != rows(60, "random", seed=2)


def test_bad_input_is_refused():
    with pytest.raises(ValueError):
        rows(-1)
    with pytest.raises(ValueError):
        rows(10, "panic")
    with pytest.raises(ValueError):
        StubRows("panic")


def test_side_table_sums_to_one():
    probs = state_probs(30, "rising")
    assert len(probs) == 30
    for t, values in probs.items():
        assert len(values) == len(State)
        assert abs(sum(values) - 1.0) < 1e-9, f"state_probs do not sum to 1 at t={t}"


# --- B1: StubRows.rows_from_file and the --rows switch ---------------------


@pytest.mark.parametrize("seconds, expected", [(180, 177), (4, 1), (3, 0), (180.5, 177)])
def test_rows_from_file_gives_1_plus_seconds_minus_4(tmp_path, seconds, expected):
    path = tmp_path / "call.wav"
    _write_silence(path, seconds)
    assert len(StubRows().rows_from_file(path)) == expected


def test_rows_from_file_picks_scenario_from_name(tmp_path):
    calm, stressed = tmp_path / "calm.wav", tmp_path / "stressed.wav"
    _write_silence(calm, 20)
    _write_silence(stressed, 20)
    assert StubRows().rows_from_file(calm) == rows(17, "calm")
    assert StubRows().rows_from_file(stressed) == rows(17, "rising")
    assert StubRows("plateau").rows_from_file(stressed) == rows(17, "plateau")


@pytest.mark.parametrize(
    "name, scenario",
    [
        ("rp_s01_en_distress_1.wav", "rising"),
        ("rp_s04_hi_rising_2.wav", "rising"),
        ("Stressed_Call.WAV", "rising"),
        ("rp_s01_en_calm_1.wav", "calm"),
        ("rp_s02_en_angry_1.wav", "calm"),
        ("rp_s03_en_promise_1.wav", "calm"),
    ],
)
def test_role_play_names_pick_the_script(tmp_path, name, scenario):
    """The dataset's distress and rising clips replay the rising script."""
    path = tmp_path / name
    _write_silence(path, 20)
    assert scenario_for_name(path) == scenario
    assert StubRows().rows_from_file(path) == rows(17, scenario)


def test_row_source_gives_177_valid_rows_for_180_s(row_source, tmp_path):
    """Runs on stub rows by default and on the real model with --rows real."""
    path = tmp_path / "call.wav"
    _write_silence(path, SECONDS)
    table = row_source.rows_from_file(path)
    assert len(table) == 177
    for row in table:
        _assert_clean(row)


def test_row_source_defaults_to_stub(row_source, request):
    if request.config.getoption("--rows") == "stub":
        assert isinstance(row_source, stub.StubRows)


# --- B2: the 11 actions ---------------------------------------------------

P, N, R = ActionClass.PRESSURE, ActionClass.NEUTRAL, ActionClass.REMEDY


def test_eleven_actions_exactly_as_in_b2():
    assert actions.ACTIONS == {
        "request_payment": P,
        "send_payment_link": P,
        "state_consequence": P,
        "send_written_demand": P,
        "acknowledge": N,
        "transfer_to_human": N,
        "schedule_callback": N,
        "end_call": N,
        "share_hardship_support_info": N,
        "offer_restructuring_plan": R,
        "accept_partial_payment": R,
    }


def test_every_action_has_one_of_three_classes():
    assert len(ActionClass) == 3
    assert len(actions.ACTIONS) == 11
    for name, cls in actions.ACTIONS.items():
        assert isinstance(cls, ActionClass), f"{name} has no valid class"
        assert actions.class_of(name) is cls
    counts = {c: list(actions.ACTIONS.values()).count(c) for c in ActionClass}
    assert counts == {P: 4, N: 5, R: 2}


def test_every_light_is_listed():
    assert set(actions.ALLOWED) == set(Band)
    assert actions.ALLOWED[Band.NORMAL] == {P, N, R}
    assert actions.ALLOWED[Band.SLOW_DOWN] == {N, R}
    assert actions.ALLOWED[Band.PROTECTED] == {N}


def test_a_stricter_light_never_allows_more():
    allowed = actions.ALLOWED
    assert allowed[Band.PROTECTED] <= allowed[Band.SLOW_DOWN] <= allowed[Band.NORMAL]


def test_unknown_action_is_pressure():
    assert actions.class_of("invented_action") is P
    assert P not in actions.ALLOWED[Band.SLOW_DOWN]
