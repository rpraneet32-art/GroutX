"""Tests for groutx.mklabels — weak label generator for A6/A7."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from groutx.mklabels import (
    COLUMNS,
    _LABELS,
    build_rows,
    emotion_labels,
    write_labels,
)


# --- emotion_labels ---------------------------------------------------------


def test_known_emotions_return_tuples():
    for emotion in ("neutral", "calm", "happy", "sad", "angry", "fearful",
                    "fear", "disgust", "surprised", "surprise", "ps"):
        result = emotion_labels(emotion)
        assert result is not None, f"{emotion!r} should be recognised"
        arousal, valence, state = result
        assert -1.0 <= arousal <= 1.0
        assert -1.0 <= valence <= 1.0
        assert state in (0, 1, 2, 3, 4)


def test_unknown_emotion_returns_none():
    assert emotion_labels("bored") is None
    assert emotion_labels("") is None
    assert emotion_labels("HAPPY") is not None  # case-insensitive


def test_case_insensitive():
    assert emotion_labels("ANGRY") == emotion_labels("angry")
    assert emotion_labels("Fearful") == emotion_labels("fearful")


def test_all_states_covered():
    states = {v[2] for v in _LABELS.values()}
    assert 0 in states  # PROTECTED-class
    assert 1 in states  # declining
    assert 2 in states  # slow-down
    assert 3 in states  # settled
    assert 4 in states  # neutral


def test_angry_state_zero():
    _, _, state = emotion_labels("angry")
    assert state == 0


def test_neutral_state_four():
    _, _, state = emotion_labels("neutral")
    assert state == 4


# --- build_rows with temp files ---------------------------------------------


def _write_split(path: Path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["file_name", "speaker_id", "pile"])
        w.writeheader()
        w.writerows(rows)


def _write_manifest(path: Path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["path", "dataset", "speaker_id", "emotion"])
        w.writeheader()
        w.writerows(rows)


def test_build_rows_basic(tmp_path):
    split = tmp_path / "train.csv"
    manifest = tmp_path / "manifest.csv"
    _write_split(split, [
        {"file_name": "clip01.wav", "speaker_id": "actor_01", "pile": "train"},
        {"file_name": "clip02.wav", "speaker_id": "actor_02", "pile": "train"},
    ])
    _write_manifest(manifest, [
        {"path": "data/raw/clip01.wav", "dataset": "RAVDESS",
         "speaker_id": "actor_01", "emotion": "angry"},
        {"path": "data/raw/clip02.wav", "dataset": "TESS",
         "speaker_id": "actor_02", "emotion": "happy"},
    ])
    rows = build_rows(split, manifest)
    assert len(rows) == 2
    names = {r["path"] for r in rows}
    assert "data/raw/clip01.wav" in names
    assert "data/raw/clip02.wav" in names


def test_build_rows_all_t_zero(tmp_path):
    split = tmp_path / "train.csv"
    manifest = tmp_path / "manifest.csv"
    _write_split(split, [
        {"file_name": "clip01.wav", "speaker_id": "actor_01", "pile": "train"},
    ])
    _write_manifest(manifest, [
        {"path": "data/raw/clip01.wav", "dataset": "RAVDESS",
         "speaker_id": "actor_01", "emotion": "neutral"},
    ])
    rows = build_rows(split, manifest)
    assert rows[0]["t"] == 0


def test_build_rows_missing_from_manifest(tmp_path, capsys):
    split = tmp_path / "train.csv"
    manifest = tmp_path / "manifest.csv"
    _write_split(split, [
        {"file_name": "absent.wav", "speaker_id": "actor_01", "pile": "train"},
    ])
    _write_manifest(manifest, [])
    rows = build_rows(split, manifest)
    assert rows == []
    captured = capsys.readouterr()
    assert "not found" in captured.err


def test_build_rows_unknown_emotion(tmp_path, capsys):
    split = tmp_path / "train.csv"
    manifest = tmp_path / "manifest.csv"
    _write_split(split, [
        {"file_name": "clip.wav", "speaker_id": "actor_01", "pile": "train"},
    ])
    _write_manifest(manifest, [
        {"path": "data/raw/clip.wav", "dataset": "X",
         "speaker_id": "actor_01", "emotion": "bored"},
    ])
    rows = build_rows(split, manifest)
    assert rows == []
    captured = capsys.readouterr()
    assert "unknown emotion" in captured.err


def test_build_rows_case_insensitive_match(tmp_path):
    split = tmp_path / "train.csv"
    manifest = tmp_path / "manifest.csv"
    _write_split(split, [
        {"file_name": "CLIP.WAV", "speaker_id": "actor_01", "pile": "train"},
    ])
    _write_manifest(manifest, [
        {"path": "data/raw/clip.wav", "dataset": "X",
         "speaker_id": "actor_01", "emotion": "calm"},
    ])
    rows = build_rows(split, manifest)
    assert len(rows) == 1


# --- write_labels -----------------------------------------------------------


def test_write_labels_creates_csv(tmp_path):
    rows = [
        {"path": "data/raw/x.wav", "t": 0, "arousal": 0.5,
         "valence": -0.7, "state": 0, "speaker": "actor_01"},
        {"path": "data/raw/y.wav", "t": 0, "arousal": 0.0,
         "valence": 0.0, "state": 4, "speaker": "actor_02"},
    ]
    out = write_labels(rows, tmp_path / "labels.csv")
    assert out.exists()
    with open(out, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == list(COLUMNS)
        data = list(reader)
    assert len(data) == 2
    assert data[0]["state"] == "0"
    assert data[1]["arousal"] == "0.0"


def test_write_labels_roundtrip(tmp_path):
    rows = [
        {"path": "p.wav", "t": 0, "arousal": -0.3, "valence": 0.4,
         "state": 3, "speaker": "s1"},
    ]
    out = write_labels(rows, tmp_path / "out.csv")
    with open(out, newline="", encoding="utf-8") as f:
        back = list(csv.DictReader(f))
    assert float(back[0]["arousal"]) == pytest.approx(-0.3)
    assert int(back[0]["state"]) == 3


# --- main (CLI) -------------------------------------------------------------


def test_main_dry_run(tmp_path, monkeypatch, capsys):
    from groutx import mklabels

    split = tmp_path / "train.csv"
    manifest = tmp_path / "manifest.csv"
    _write_split(split, [
        {"file_name": "clip.wav", "speaker_id": "sp1", "pile": "train"},
    ])
    _write_manifest(manifest, [
        {"path": "raw/clip.wav", "dataset": "X",
         "speaker_id": "sp1", "emotion": "angry"},
    ])
    monkeypatch.setattr(mklabels, "TRAIN_SPLIT", split)
    monkeypatch.setattr(mklabels, "MANIFEST", manifest)
    ret = mklabels.main(["--dry-run"])
    assert ret == 0
    captured = capsys.readouterr()
    assert "rows: 1" in captured.out


def test_main_writes_file(tmp_path, monkeypatch):
    from groutx import mklabels

    split = tmp_path / "train.csv"
    manifest = tmp_path / "manifest.csv"
    out = tmp_path / "out.csv"
    _write_split(split, [
        {"file_name": "clip.wav", "speaker_id": "sp1", "pile": "train"},
    ])
    _write_manifest(manifest, [
        {"path": "raw/clip.wav", "dataset": "X",
         "speaker_id": "sp1", "emotion": "happy"},
    ])
    monkeypatch.setattr(mklabels, "TRAIN_SPLIT", split)
    monkeypatch.setattr(mklabels, "MANIFEST", manifest)
    ret = mklabels.main(["--out", str(out)])
    assert ret == 0
    assert out.exists()
    with open(out, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 1
    assert rows[0]["speaker"] == "sp1"
