"""Tests for work unit 2.3 calibration maths (no dataset needed)."""

from __future__ import annotations

import pytest

from pathlib import Path

from groutx.calibrate import (
    LABEL_COLUMNS,
    MissingAudio,
    calibrate,
    ccc,
    check_labels,
    missing_audio,
    pick_layers,
    uar,
)


def test_ccc_perfect_agreement_is_one():
    x = [1.0, 2.0, 3.0, 4.0, 5.0]
    assert ccc(x, x) == pytest.approx(1.0)


def test_ccc_known_value():
    # Lin's CCC for y = [1, 2, 4] against x = [1, 2, 3] is 6/7.
    assert ccc([1.0, 2.0, 3.0], [1.0, 2.0, 4.0]) == pytest.approx(6.0 / 7.0)


def test_ccc_constant_series_carry_no_information():
    assert ccc([1.0, 1.0, 1.0], [2.0, 2.0, 2.0]) == 0.0


def test_ccc_guards_empty_and_mismatched():
    assert ccc([], []) == 0.0
    assert ccc([1.0], [1.0, 2.0]) == 0.0


def test_uar_perfect_is_one():
    assert uar([0, 0, 1, 1], [0, 0, 1, 1]) == pytest.approx(1.0)


def test_uar_known_value():
    # class 0: 1 of 2 right; class 1: 2 of 2 right -> mean recall 0.75
    assert uar([0, 0, 1, 1], [0, 1, 1, 1]) == pytest.approx(0.75)


def test_uar_ignores_absent_classes():
    # Only class 2 occurs, so a class never seen does not lower the mean.
    assert uar([2, 2], [2, 2]) == pytest.approx(1.0)


def _row(layers, ccc_arousal, ccc_valence, uar_value):
    return {
        "layers": float(layers),
        "ccc_arousal": ccc_arousal,
        "ccc_valence": ccc_valence,
        "uar": uar_value,
    }


def test_pick_takes_the_best_mean():
    table = [
        _row(1, 0.10, 0.10, 0.10),
        _row(8, 0.50, 0.50, 0.50),
        _row(24, 0.40, 0.40, 0.40),
    ]
    assert pick_layers(table) == 8


def test_pick_breaks_a_tie_with_fewer_layers():
    table = [
        _row(4, 0.5, 0.5, 0.5),
        _row(2, 0.5, 0.5, 0.5),
        _row(8, 0.5, 0.5, 0.5),
    ]
    assert pick_layers(table) == 2


def test_pick_refuses_an_empty_table():
    with pytest.raises(ValueError):
        pick_layers([])


def _labels(name):
    return {name: [{"t": 0.0, "arousal": 0.0, "valence": 0.0, "state": 4}]}


def test_missing_audio_names_every_absent_file(tmp_path):
    labels = _labels("here.wav") | _labels("gone_a.wav") | _labels("gone_b.wav")
    (tmp_path / "here.wav").write_bytes(b"")
    assert missing_audio(labels, tmp_path) == ["gone_a.wav", "gone_b.wav"]


def test_calibrate_stops_on_missing_audio(tmp_path):
    with pytest.raises(MissingAudio) as exc:
        calibrate(_labels("nope.wav"), tmp_path)
    assert exc.value.names == ["nope.wav"]
    assert "nope.wav" in str(exc.value)


# --- label-file checker ----------------------------------------------------


def _split(tmp_path) -> Path:
    path = tmp_path / "calibration.csv"
    path.write_text("dataset,speaker\nRAVDESS,RA_003\n", encoding="utf-8")
    return path


def _labels_csv(tmp_path, header: str, rows: str) -> Path:
    path = tmp_path / "labels.csv"
    path.write_text(header + "\n" + rows, encoding="utf-8")
    return path


GOOD_HEADER = ",".join(LABEL_COLUMNS)


def test_template_has_the_exact_columns():
    template = Path(__file__).resolve().parent.parent / "data/labels/calibration.template.csv"
    with open(template, encoding="utf-8") as handle:
        header = handle.readline().strip()
    assert header == GOOD_HEADER


def test_check_labels_accepts_a_good_file(tmp_path):
    audio = tmp_path / "audio"
    audio.mkdir()
    (audio / "a.wav").write_bytes(b"")
    labels = _labels_csv(tmp_path, GOOD_HEADER, "a.wav,0,0.1,0.2,4,RA_003")
    assert check_labels(labels, _split(tmp_path), audio) == []


def test_check_labels_rejects_unknown_columns(tmp_path):
    labels = _labels_csv(tmp_path, GOOD_HEADER + ",mood", "a.wav,0,0.1,0.2,4,RA_003,x")
    problems = check_labels(labels, _split(tmp_path), tmp_path)
    assert any(p.startswith("unknown columns: mood") for p in problems)


def test_check_labels_rejects_a_speaker_outside_the_split(tmp_path):
    labels = _labels_csv(tmp_path, GOOD_HEADER, "a.wav,0,0.1,0.2,4,RA_999")
    (tmp_path / "a.wav").write_bytes(b"")
    problems = check_labels(labels, _split(tmp_path), tmp_path)
    assert any("RA_999" in p and "calibration.csv" in p for p in problems)


def test_check_labels_names_every_missing_audio_file(tmp_path):
    labels = _labels_csv(
        tmp_path,
        GOOD_HEADER,
        "a.wav,0,0.1,0.2,4,RA_003\nb.wav,0,0.1,0.2,4,RA_003",
    )
    problems = check_labels(labels, _split(tmp_path), tmp_path)
    joined = " ".join(problems)
    assert "missing audio files" in joined
    assert "a.wav" in joined and "b.wav" in joined
