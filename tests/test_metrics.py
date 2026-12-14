"""Tests for C6, the metrics in ``eval/run_metrics.py`` (work unit 5.1).

Every test uses small stub arrays, so no audio, labels or model are needed.
"""

from __future__ import annotations

import json

import pytest

from eval.run_metrics import (
    ccc,
    fairness_gap,
    group_scores,
    latch_scores,
    latency_p95,
    report,
    uar,
    wer,
    wer_total,
)


# --- CCC and UAR: one implementation, owned by groutx.calibrate -------------


def test_ccc_is_the_shared_one():
    assert ccc([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]) == pytest.approx(1.0)
    assert ccc([1.0, 2.0, 3.0], [1.0, 2.0, 4.0]) == pytest.approx(6.0 / 7.0)


def test_uar_is_the_shared_one():
    assert uar([0, 0, 1, 1], [0, 0, 1, 1]) == pytest.approx(1.0)
    assert uar([0, 0, 1, 1], [0, 1, 1, 1]) == pytest.approx(0.75)


# --- WER --------------------------------------------------------------------


def test_same_text_is_zero():
    assert wer("I can pay this week", "I can pay this week") == 0.0


def test_case_and_punctuation_do_not_count():
    assert wer("I can pay, this week.", "i can pay this week") == 0.0


def test_one_wrong_word_in_five():
    assert wer("a b c d e", "a b c d x") == pytest.approx(0.2)


def test_one_missing_word():
    assert wer("a b c d", "a b c") == pytest.approx(0.25)


def test_one_extra_word():
    assert wer("a b c", "a b c d") == pytest.approx(1.0 / 3.0)


def test_empty_reference_raises():
    with pytest.raises(ValueError, match="reference word"):
        wer("", "some text")


def test_total_is_edits_over_all_words_not_a_mean_of_rates():
    pairs = [("a b", "a b"), ("a b c d", "a b x d")]
    # 1 edit over 6 reference words, not the mean of 0.0 and 0.25.
    assert wer_total(pairs) == pytest.approx(1.0 / 6.0)


def test_total_of_no_pairs_raises():
    with pytest.raises(ValueError, match="reference word"):
        wer_total([])


# --- Fairness gap -----------------------------------------------------------


def test_gap_of_unequal_groups():
    assert fairness_gap({"f": 0.90, "m": 0.66}) == pytest.approx(0.24)


def test_gap_is_zero_for_equal_groups():
    assert fairness_gap({"f": 0.80, "m": 0.80}) == 0.0


def test_gap_of_one_group_is_zero():
    assert fairness_gap({"f": 0.70}) == 0.0


def test_gap_rejects_bad_input():
    with pytest.raises(ValueError):
        fairness_gap({})
    with pytest.raises(ValueError):
        fairness_gap({"f": float("nan"), "m": 0.5})


def test_group_scores_use_one_uar_per_group():
    truth = [0, 0, 1, 1, 0, 0, 1, 1]
    pred = [0, 0, 1, 1, 1, 1, 1, 1]
    groups = ["f", "f", "f", "f", "m", "m", "m", "m"]
    scores = group_scores(truth, pred, groups)
    assert scores == {"f": pytest.approx(1.0), "m": pytest.approx(0.5)}
    assert fairness_gap(scores) == pytest.approx(0.5)


def test_group_scores_reject_different_lengths():
    with pytest.raises(ValueError):
        group_scores([0, 1], [0, 1], ["f"])


# --- Latency p95 ------------------------------------------------------------


def test_p95_of_a_known_list():
    samples = list(range(1, 101))  # 1 to 100
    assert latency_p95(samples) == pytest.approx(95.05)


def test_p95_of_one_sample_is_that_sample():
    assert latency_p95([0.02]) == pytest.approx(0.02)


def test_p95_of_empty_raises():
    with pytest.raises(ValueError, match="sample"):
        latency_p95([])


def test_p95_rejects_negative_or_bad_times():
    with pytest.raises(ValueError, match="negative"):
        latency_p95([0.01, -0.02])
    with pytest.raises(ValueError, match="not a number"):
        latency_p95([0.01, float("nan")])


# --- Latch recall and precision --------------------------------------------


def test_latch_scores_known_value():
    truth = [True, True, True, False, False]
    pred = [True, True, False, True, False]
    # 2 of 3 real latches found, 2 of 3 latched seconds correct.
    got = latch_scores(truth, pred)
    assert got["recall"] == pytest.approx(2.0 / 3.0)
    assert got["precision"] == pytest.approx(2.0 / 3.0)
    assert got["hits"] == 2.0
    assert got["false_alarms"] == 1.0
    assert got["missed"] == 1.0


def test_latch_perfect_scores_are_one():
    got = latch_scores([True, False, True], [True, False, True])
    assert got["recall"] == 1.0
    assert got["precision"] == 1.0


def test_latch_with_no_positive_case_is_zero_not_a_crash():
    got = latch_scores([False, False], [True, False])
    assert got["recall"] == 0.0
    assert got["precision"] == 0.0


def test_latch_rejects_different_lengths():
    with pytest.raises(ValueError):
        latch_scores([True], [True, False])


# --- The whole row ----------------------------------------------------------


STUB = {
    "arousal": {"truth": [0.1, 0.5, -0.2], "pred": [0.1, 0.4, -0.1]},
    "valence": {"truth": [-0.5, 0.0, 0.5], "pred": [-0.4, 0.1, 0.5]},
    "state": {"truth": [0, 1, 2, 3, 4], "pred": [0, 1, 2, 3, 4]},
    "wer": [{"ref": "I can pay", "hyp": "I can pay"}],
    "latency_s": [0.02, 0.03, 0.01],
    "latch": {"truth": [True, False], "pred": [True, False]},
    "groups": {
        "gender": {"truth": [0, 0, 1, 1], "pred": [0, 0, 1, 0],
                   "group": ["f", "f", "m", "m"]},
    },
}


def test_report_has_every_number_from_the_plan():
    table = report(STUB)
    for name in (
        "ccc_arousal",
        "ccc_valence",
        "uar_state",
        "wer",
        "latency_p95_s",
        "latch_recall",
        "latch_precision",
        "fairness_gap_gender",
        "fairness_gap_age",
        "fairness_gap_language",
    ):
        assert name in table
    assert table["uar_state"] == pytest.approx(1.0)
    assert table["wer"] == pytest.approx(0.0)
    assert table["latch_recall"] == pytest.approx(1.0)
    # f: both right (1.0); m: one of two right (0.5). Gap = 0.5.
    assert table["fairness_gap_gender"] == pytest.approx(0.5)


def test_missing_sections_say_not_attempted_not_zero():
    table = report({})
    for name, value in table.items():
        assert isinstance(value, str), f"{name} should be text, got {value!r}"
        assert value.startswith("not attempted: ")


# --- The command line -------------------------------------------------------


def test_cli_prints_the_table(tmp_path, capsys):
    from eval.run_metrics import main

    path = tmp_path / "inputs.json"
    path.write_text(json.dumps(STUB), encoding="utf-8")
    assert main(["--input", str(path)]) == 0
    out = capsys.readouterr().out
    assert "uar_state: 1.000" in out
    assert "fairness_gap_gender: " in out


def test_cli_writes_json_when_asked(tmp_path):
    from eval.run_metrics import main

    path = tmp_path / "inputs.json"
    path.write_text(json.dumps(STUB), encoding="utf-8")
    out = tmp_path / "table.json"
    assert main(["--input", str(path), "--json", str(out)]) == 0
    assert json.loads(out.read_text(encoding="utf-8"))["wer"] == pytest.approx(0.0)


def test_cli_stops_when_the_input_is_absent(tmp_path, capsys):
    from eval.run_metrics import main

    assert main(["--input", str(tmp_path / "missing.json")]) == 2
    err = capsys.readouterr().err
    assert "metrics input missing" in err


def test_cli_stops_on_bad_input(tmp_path, capsys):
    from eval.run_metrics import main

    path = tmp_path / "inputs.json"
    path.write_text(json.dumps({"state": {"truth": [0, 0]}}), encoding="utf-8")
    assert main(["--input", str(path)]) == 2
    assert "pred" in capsys.readouterr().err


# --- WER in a script that is not Latin -------------------------------------


def test_hindi_text_is_measured_not_empty():
    """Devanagari letters and marks are words, so a Hindi reference counts."""
    assert wer("नमस्ते दुनिया", "नमस्ते दुनिया") == 0.0


def test_one_wrong_hindi_word_in_two():
    assert wer("नमस्ते दुनिया", "नमस्ते दोस्त") == pytest.approx(0.5)


def test_hindi_words_are_not_split_at_the_marks():
    from eval.run_metrics import _words

    assert _words("नमस्ते दुनिया") == ["नमस्ते", "दुनिया"]


def test_hindi_corpus_wer_is_weighted_by_words():
    pairs = [("नमस्ते दुनिया", "नमस्ते दुनिया"), ("एक दो तीन चार", "एक दो तीन पाँच")]
    assert wer_total(pairs) == pytest.approx(1.0 / 6.0)


def test_an_apostrophe_keeps_one_word():
    from eval.run_metrics import _words

    assert _words("Don't stop") == ["don't", "stop"]
