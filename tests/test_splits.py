"""Tests for the frozen splits of work unit 0.4 (C5).

The exit test says: three speaker-disjoint sets — train / calibration / final
test; the hash goes in the repo, so the split cannot change without a diff.
"""

from __future__ import annotations

import csv
import hashlib
import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ROOT / "data" / "splits"


def load_make_splits():
    spec = importlib.util.spec_from_file_location("make_splits", SPLITS / "make_splits.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ms = load_make_splits()


def read_pile(name: str) -> list[dict[str, str]]:
    with open(SPLITS / f"{name}.csv", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def shipped_rows() -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for pile in ms.PILES:
        rows.extend(read_pile(pile))
    return sorted(rows, key=lambda row: (row["file_name"], row["pile"]))


def hash_of(rows: list[dict[str, str]]) -> str:
    digest = hashlib.sha256()
    for row in rows:
        digest.update(",".join(row[name] for name in ms.COLUMNS).encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def test_the_shipped_hash_matches_a_fresh_build():
    rows = ms.all_rows()
    assert ms.find_problems(rows) == []
    written = (SPLITS / "SPLIT_HASH.txt").read_text(encoding="utf-8").strip()
    assert written == hash_of(rows)


def test_the_shipped_files_hold_the_rows_we_build():
    assert shipped_rows() == ms.all_rows()


def test_no_speaker_sits_in_two_piles():
    pile_of: dict[str, str] = {}
    for row in shipped_rows():
        speaker, pile = row["speaker_id"], row["pile"]
        assert pile_of.setdefault(speaker, pile) == pile, f"{speaker} is in {pile_of[speaker]} and {pile}"


def test_the_roleplay_clips_are_split_by_speaker():
    rows = [row for row in shipped_rows() if row["file_name"].startswith("rp_")]
    assert rows, "no role-play clip is in a split"
    for row in rows:
        want = "calibration" if row["speaker_id"] in ms.CALIBRATION_SPEAKERS else "final_test"
        assert row["pile"] == want
        for script_id, word in ms.SCRIPT_NUMBERS.items():
            if f"_{script_id}_" in row["file_name"]:
                assert row["script_id"] == str(word)
                break
        else:
            pytest.fail(f"{row['file_name']}: no script word in the name")


def test_every_clip_is_in_one_pile_only():
    names = [row["file_name"] for row in shipped_rows()]
    assert len(names) == len(set(names))


def test_every_row_has_words_in_all_five_cells():
    for row in shipped_rows():
        assert tuple(row) == ms.COLUMNS
        for name in ms.COLUMNS:
            assert row[name].strip(), f"{row['file_name']}: empty {name}"


def test_a_speaker_in_two_piles_is_a_problem():
    rows = [
        {"file_name": "a.wav", "speaker_id": "s01", "pile": "calibration", "language": "en", "script_id": "1"},
        {"file_name": "b.wav", "speaker_id": "s01", "pile": "final_test", "language": "en", "script_id": "1"},
    ]
    problems = ms.find_problems(rows)
    assert any("s01" in line and "calibration" in line for line in problems)


def test_a_clip_twice_is_a_problem():
    row = {"file_name": "a.wav", "speaker_id": "s01", "pile": "calibration", "language": "en", "script_id": "1"}
    problems = ms.find_problems([row, dict(row, pile="final_test")])
    assert any("a.wav: twice" in line for line in problems)


def test_a_missing_script_word_stops_the_build(tmp_path):
    path = tmp_path / "clips.csv"
    path.write_text(
        "file,speaker,language,scenario,needs_human,padded,outcome\n"
        "rp_s01_en_anxious_1.wav,s01,en,anxious,yes,no,kept\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="no script number"):
        ms.read_roleplay(path)


def test_a_speaker_in_no_pile_stops_the_build(tmp_path):
    path = tmp_path / "clips.csv"
    path.write_text(
        "file,speaker,language,scenario,needs_human,padded,outcome\n"
        "rp_s09_en_calm_1.wav,s09,en,calm,no,no,kept\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="in no pile"):
        ms.read_roleplay(path)


def test_the_cli_writes_nothing_when_a_row_is_bad(tmp_path, monkeypatch):
    """A bad row must stop the run before the frozen files change."""
    bad = [
        {"file_name": "a.wav", "speaker_id": "s01", "pile": "calibration", "language": "en", "script_id": "1"},
        {"file_name": "b.wav", "speaker_id": "s01", "pile": "final_test", "language": "en", "script_id": "1"},
    ]
    monkeypatch.setattr(ms, "all_rows", lambda: bad)

    assert ms.main(tmp_path) == 1
    assert list(tmp_path.iterdir()) == []


def test_the_cli_writes_the_files_when_all_rows_are_sound(tmp_path, monkeypatch):
    rows = [
        {"file_name": "a.wav", "speaker_id": "s01", "pile": "calibration", "language": "en", "script_id": "1"},
        {"file_name": "b.wav", "speaker_id": "s04", "pile": "final_test", "language": "en", "script_id": "1"},
    ]
    monkeypatch.setattr(ms, "all_rows", lambda: rows)
    monkeypatch.setattr(ms, "find_problems", lambda rows: [])

    assert ms.main(tmp_path) == 0
    assert (tmp_path / "train.csv").exists()
    assert (tmp_path / "SPLIT_HASH.txt").exists()
