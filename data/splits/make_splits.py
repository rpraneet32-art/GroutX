#!/usr/bin/env python3
"""Freeze the splits for work unit 0.4, one row per clip.

The exit test says: three speaker-disjoint sets — train / calibration / final
test; the hash goes in the repo, so the split cannot change without a diff.

This script writes three CSVs with these columns:

    file_name,speaker_id,pile,language,script_id

Where a clip goes:

    train        every clip of the external datasets in ``data/manifest.csv``
                 (RAVDESS, TESS and CREMA-D), because we train on them.
    calibration  our role-play clips from s01, s02 and s03.
    final_test   our role-play clips from s04, s05 and s06.

The role-play clips come from ``data/labels/roleplay_labels.csv``, the sheet
that already holds the speaker, the language and the script word. No speaker
sits in two piles, so a voice is never in train and in the final test at once.

``script_id`` is the script number of the recording guide: 1 calm, 2 angry,
3 rising, 4 distress, 5 promise, 6 relative and 7 bad_line. For an external
clip it is the ``sentence_id`` of the manifest.

``SPLIT_HASH.txt`` holds the SHA-256 of every row, in file-name order. A silent
change to a pile changes the hash, so the check fails.

Run: python data/splits/make_splits.py
"""

from __future__ import annotations

import csv
import hashlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
MANIFEST = ROOT / "data" / "manifest.csv"
LABELS = ROOT / "data" / "labels" / "roleplay_labels.csv"

COLUMNS = ("file_name", "speaker_id", "pile", "language", "script_id")
PILES = ("train", "calibration", "final_test")

CALIBRATION_SPEAKERS = ("s01", "s02", "s03")
FINAL_TEST_SPEAKERS = ("s04", "s05", "s06")

# The script number of the recording guide, keyed by the word in the file name.
SCRIPT_NUMBERS = {
    "calm": 1,
    "angry": 2,
    "rising": 3,
    "distress": 4,
    "promise": 5,
    "relative": 6,
    "bad_line": 7,
}

# Every external dataset here is English. The manifest leaves the cell empty.
DEFAULT_LANGUAGE = "en"


def read_manifest(path: Path = MANIFEST) -> list[dict[str, str]]:
    """The external clips, one row per clip. A clip with no speaker is skipped."""
    with open(path, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        header = tuple(reader.fieldnames or ())
        missing = [name for name in ("path", "speaker_id") if name not in header]
        if missing:
            raise ValueError(f"{path}: no column {', '.join(missing)}")
        rows = []
        for row in reader:
            speaker = (row.get("speaker_id") or "").strip()
            where = (row.get("path") or "").strip()
            if not speaker or not where:
                continue
            rows.append(
                {
                    "file_name": Path(where).name,
                    "speaker_id": speaker,
                    "pile": "train",
                    "language": (row.get("language") or "").strip() or DEFAULT_LANGUAGE,
                    "script_id": (row.get("sentence_id") or "").strip(),
                }
            )
        return rows


def read_roleplay(path: Path = LABELS) -> list[dict[str, str]]:
    """Our role-play clips, one row per clip, with the pile from the speaker."""
    with open(path, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        header = tuple(reader.fieldnames or ())
        missing = [name for name in ("file", "speaker", "language", "scenario") if name not in header]
        if missing:
            raise ValueError(f"{path}: no column {', '.join(missing)}")
        rows = []
        for row in reader:
            speaker = (row.get("speaker") or "").strip()
            script = SCRIPT_NUMBERS.get((row.get("scenario") or "").strip())
            if script is None:
                raise ValueError(f"{path}: {row.get('file')}: no script number for {row.get('scenario')!r}")
            if speaker in CALIBRATION_SPEAKERS:
                pile = "calibration"
            elif speaker in FINAL_TEST_SPEAKERS:
                pile = "final_test"
            else:
                raise ValueError(f"{path}: {row.get('file')}: speaker {speaker!r} is in no pile")
            rows.append(
                {
                    "file_name": (row.get("file") or "").strip(),
                    "speaker_id": speaker,
                    "pile": pile,
                    "language": (row.get("language") or "").strip() or DEFAULT_LANGUAGE,
                    "script_id": str(script),
                }
            )
        return rows


def all_rows() -> list[dict[str, str]]:
    """Every clip in the project, sorted by file name."""
    return sorted(read_manifest() + read_roleplay(), key=lambda row: (row["file_name"], row["pile"]))


def write(rows: list[dict[str, str]], out_dir: Path = HERE) -> dict[str, object]:
    """Write one CSV per pile and the hash. Returns a short report."""
    out_dir.mkdir(parents=True, exist_ok=True)
    counts: dict[str, int] = {}
    for pile in PILES:
        members = [row for row in rows if row["pile"] == pile]
        counts[pile] = len(members)
        with open(out_dir / f"{pile}.csv", "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=COLUMNS, lineterminator="\n")
            writer.writeheader()
            writer.writerows(members)
    digest = hashlib.sha256()
    for row in rows:
        digest.update(",".join(row[name] for name in COLUMNS).encode("utf-8"))
        digest.update(b"\n")
    frozen = digest.hexdigest()
    (out_dir / "SPLIT_HASH.txt").write_text(frozen + "\n", encoding="utf-8")
    return {"rows": len(rows), "per_pile": counts, "hash": frozen}


def find_problems(rows: list[dict[str, str]]) -> list[str]:
    """Every fault in the rows. An empty list means the split is sound."""
    out: list[str] = []
    seen: dict[str, str] = {}
    speaker_pile: dict[str, str] = {}
    for row in rows:
        name = row["file_name"]
        if name in seen:
            out.append(f"{name}: twice, in {seen[name]} and in {row['pile']}")
        seen[name] = row["pile"]
        speaker = row["speaker_id"]
        if speaker in speaker_pile and speaker_pile[speaker] != row["pile"]:
            out.append(f"{speaker}: in {speaker_pile[speaker]} and in {row['pile']}")
        speaker_pile[speaker] = row["pile"]
        if not row["script_id"]:
            out.append(f"{name}: no script_id")
        if not row["language"]:
            out.append(f"{name}: no language")

    speakers_by_pile: dict[str, set[str]] = {pile: set() for pile in PILES}
    for row in rows:
        speakers_by_pile[row["pile"]].add(row["speaker_id"])
    for speaker in CALIBRATION_SPEAKERS:
        if speaker not in speakers_by_pile["calibration"]:
            out.append(f"calibration: speaker {speaker} is missing")
    for speaker in FINAL_TEST_SPEAKERS:
        if speaker not in speakers_by_pile["final_test"]:
            out.append(f"final_test: speaker {speaker} is missing")
    return out


def main(out_dir: Path = HERE) -> int:
    """Check every row first, then write the frozen files only when all are sound.

    The files hold the hash that the tests compare with, so a bad row must stop
    the run before any file changes.
    """
    rows = all_rows()
    problems = find_problems(rows)
    if problems:
        print(f"problems: {problems}")
        print("nothing written: the frozen split files are unchanged")
        return 1

    report = write(rows, out_dir)
    speakers: dict[str, list[str]] = {pile: [] for pile in PILES}
    for row in rows:
        if row["speaker_id"] not in speakers[row["pile"]]:
            speakers[row["pile"]].append(row["speaker_id"])

    print(f"rows: {report['rows']}")
    for pile in PILES:
        print(f"  {pile}: {report['per_pile'][pile]} clips, speakers {', '.join(sorted(speakers[pile]))}")
    print(f"SHA-256: {report['hash']}")
    print("problems: []")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
