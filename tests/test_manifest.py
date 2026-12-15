"""Tests for the C2 manifest: labels from names, and the written table."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from groutx import manifest as mf


# --- names ----------------------------------------------------------------


def test_ravdess_name_carries_the_labels():
    row = mf.ravdess_row(Path("data/raw/ravdess/Actor_03/03-01-05-01-02-01-03.wav"))
    assert row is not None
    assert row.dataset == "RAVDESS"
    assert row.emotion == "angry"
    assert row.speaker_id == "actor_03"
    assert row.gender == "male"
    assert row.sentence_id == "02"
    assert row.language == "en"
    assert row.age_band == ""


def test_ravdess_even_actor_is_female():
    row = mf.ravdess_row(Path("data/raw/ravdess/Actor_12/03-01-01-01-01-01-12.wav"))
    assert row is not None
    assert row.gender == "female"
    assert row.emotion == "neutral"


def test_ravdess_bad_names_are_refused():
    assert mf.ravdess_row(Path("data/raw/ravdess/Actor_03/clip.wav")) is None
    assert mf.ravdess_row(Path("data/raw/ravdess/Actor_03/03-01-09-01-01-01-03.wav")) is None
    assert mf.ravdess_row(Path("data/raw/ravdess/Actor_03/03-01-05-01-01-01-99.wav")) is None


def test_tess_name_carries_the_labels():
    row = mf.tess_row(Path("data/raw/tess/OAF_angry/OAF_back_angry.wav"))
    assert row is not None
    assert row.dataset == "TESS"
    assert row.speaker_id == "OAF"
    assert row.gender == "female"
    assert row.age_band == "60-69"
    assert row.emotion == "angry"
    assert row.sentence_id == "back"


def test_tess_younger_speaker_band():
    row = mf.tess_row(Path("data/raw/tess/YAF_sad/YAF_back_sad.wav"))
    assert row is not None
    assert row.age_band == "18-29"
    assert row.speaker_id == "YAF"


def test_tess_surprise_folder_and_word():
    row = mf.tess_row(Path("data/raw/tess/OAF_Pleasant_surprise/OAF_back_ps.wav"))
    assert row is not None
    assert row.emotion == "surprise"
    row = mf.tess_row(Path("data/raw/tess/YAF_pleasant_surprised/YAF_back_ps.wav"))
    assert row is not None
    assert row.emotion == "surprise"


def test_tess_factor_uses_the_folder_when_the_word_is_unknown():
    row = mf.tess_row(Path("data/raw/tess/OAF_Fear/OAF_back.wav"))
    assert row is not None
    assert row.emotion == "fear"


def test_crema_d_name_uses_the_frozen_split_speaker_id():
    row = mf.crema_d_row(Path("data/raw/crema-d/1001_DFA_ANG_XX.wav"))
    assert row is not None
    assert row.dataset == "CREMA-D"
    assert row.speaker_id == "CR_001"
    assert row.emotion == "angry"
    assert row.sentence_id == "DFA"
    assert mf.crema_d_row(Path("data/raw/crema-d/1092_DFA_ANG_XX.wav")) is None


def test_tess_bad_names_are_refused():
    assert mf.tess_row(Path("data/raw/tess/OAF_angry/back_angry.wav")) is None
    assert mf.tess_row(Path("data/raw/tess/unknown/OAF_back_unknown.wav")) is None


def test_roleplay_name_carries_the_labels():
    row = mf.roleplay_row(Path("data/raw/roleplay/rp_s03_hi_distress_1.wav"))
    assert row is not None
    assert row.dataset == "ROLEPLAY"
    assert row.speaker_id == "s03"
    assert row.language == "hi"
    assert row.emotion == "distress"
    assert row.gender == ""
    assert mf.roleplay_row(Path("data/raw/roleplay/random.wav")) is None


def test_age_band_is_one_decade():
    assert mf.age_band(26) == "20-29"
    assert mf.age_band(64) == "60-69"


# --- scanning and writing -------------------------------------------------


def touch(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"")
    return path


def test_scan_counts_per_dataset(tmp_path):
    touch(tmp_path / "ravdess" / "Actor_01" / "03-01-05-01-01-01-01.wav")
    touch(tmp_path / "ravdess" / "Actor_02" / "03-01-05-01-01-01-02.wav")
    touch(tmp_path / "tess" / "OAF_angry" / "OAF_back_angry.wav")
    touch(tmp_path / "tess" / "OAF_angry" / "notes.txt")

    rows, report = mf.scan(tmp_path)
    assert report["total"] == 3
    assert report["per_dataset"] == {"ravdess": 2, "tess": 1}
    assert {"roleplay", "crema-d"}.issubset(report["missing"])
    assert report["unread"] == 0


def test_scan_names_a_file_it_cannot_read(tmp_path):
    touch(tmp_path / "ravdess" / "Actor_01" / "mystery.wav")
    rows, report = mf.scan(tmp_path)
    assert rows == []
    assert report["unread"] == 1


def test_write_csv_keeps_the_plan_column_order(tmp_path):
    rows = [mf.ravdess_row(Path("data/raw/ravdess/Actor_01/03-01-05-01-01-01-01.wav"))]
    out = mf.write_csv([row for row in rows if row], tmp_path / "manifest.csv")
    with open(out, newline="", encoding="utf-8") as handle:
        header = next(csv.reader(handle))
    assert tuple(header) == mf.COLUMNS


def test_shipped_manifest_uses_frozen_split_ids():
    rows = mf.read_manifest()

    assert mf.check(rows) == []
    assert {row.dataset for row in rows}.issubset(mf.DATASET_IDS)
    assert all(row.speaker_id.startswith("actor_")
               for row in rows if row.dataset == "RAVDESS")
    assert {row.speaker_id for row in rows if row.dataset == "TESS"}.issubset(
        {"OAF", "OA", "YAF"}
    )
    assert all(row.speaker_id.startswith("CR_")
               for row in rows if row.dataset == "CREMA-D")


def test_check_finds_a_duplicate(tmp_path):
    row = mf.ravdess_row(Path("data/raw/ravdess/Actor_01/03-01-05-01-01-01-01.wav"))
    assert row is not None
    problems = mf.check([row, row])
    assert any("two rows" in line for line in problems)


def test_check_passes_on_a_good_row():
    row = mf.tess_row(Path("data/raw/tess/OAF_angry/OAF_back_angry.wav"))
    assert row is not None
    assert mf.check([row]) == []


def test_rows_for_split_matches_frozen_ids_and_reports_missing_speakers(tmp_path):
    split = tmp_path / "train.csv"
    split.write_text(
        "dataset,speaker\nRAVDESS,actor_03\nCREMA-D,CR_010\nTESS,YAF\n",
        encoding="utf-8",
    )
    rows = [
        mf.ravdess_row(Path("data/raw/ravdess/Actor_03/03-01-05-01-02-01-03.wav")),
        mf.tess_row(Path("data/raw/tess/YAF_sad/YAF_back_sad.wav")),
    ]

    selected, missing = mf.rows_for_split([row for row in rows if row], split)

    assert {(row.dataset, row.speaker_id) for row in selected} == {
        ("RAVDESS", "actor_03"), ("TESS", "YAF")
    }
    assert missing == [("CREMA-D", "CR_010")]


def test_the_shipped_manifest_matches_the_downloads():
    rows, report = mf.scan()
    if {"ravdess", "tess"} & set(report["missing"]):
        pytest.skip("the downloads are not on this machine")
    assert mf.check(rows) == []
    assert report["per_dataset"].get("ravdess") == 1440
    assert report["per_dataset"].get("tess") == 2800


# --- the join against the shipped split files ------------------------------


def test_rows_for_split_reads_the_shipped_train_split():
    """Train split has only RAVDESS and TESS; manifest now also has 62 role-play rows."""
    rows = mf.read_manifest()
    shard = Path(__file__).resolve().parents[1] / "data" / "splits" / "train.csv"

    selected, missing = mf.rows_for_split(rows, shard)

    assert missing == []
    assert len(selected) == 4240
    assert len(rows) == 4302  # 1440 RAVDESS + 2800 TESS + 62 role-play
    assert {row.dataset for row in selected} == {"RAVDESS", "TESS"}


def test_rows_for_split_reads_a_shipped_roleplay_split():
    """Calibration split joins its 32 role-play clips now that the manifest has them."""
    rows = mf.read_manifest()
    shard = Path(__file__).resolve().parents[1] / "data" / "splits" / "calibration.csv"

    selected, missing = mf.rows_for_split(rows, shard)

    assert missing == []
    assert len(selected) == 32
    assert all(row.dataset == "ROLEPLAY" for row in selected)


def test_rows_for_split_names_the_clip_that_is_absent(tmp_path):
    split = tmp_path / "train.csv"
    split.write_text(
        "file_name,speaker_id,pile,language,script_id\n"
        "03-01-05-01-02-01-03.wav,actor_03,train,en,02\n"
        "nowhere.wav,actor_03,train,en,02\n",
        encoding="utf-8",
    )
    row = mf.ravdess_row(Path("data/raw/ravdess/Actor_03/03-01-05-01-02-01-03.wav"))
    assert row is not None

    selected, missing = mf.rows_for_split([row], split)

    assert [item.path for item in selected] == [row.path]
    assert missing == [("actor_03", "nowhere.wav")]


def test_rows_for_split_rejects_a_sheet_with_no_known_columns(tmp_path):
    split = tmp_path / "odd.csv"
    split.write_text("clip,who\n03-01-05-01-02-01-03.wav,actor_03\n", encoding="utf-8")
    with pytest.raises(ValueError, match="needs file_name"):
        mf.rows_for_split(mf.read_manifest(), split)
