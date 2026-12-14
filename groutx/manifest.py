"""Dataset manifest (C2): one table, one row per clip.

The downloads carry their labels in the file and folder names. This tool reads
those names and writes the table that every later task reads:

    python -m groutx.manifest            # write data/manifest.csv and print counts
    python -m groutx.manifest --dry-run  # print the counts only

The columns are fixed by the plan:

    path, dataset, speaker_id, emotion, gender, age_band, language, sentence_id

Where each label comes from:

    RAVDESS  03-01-05-01-02-01-12.wav -> emotion 05 = angry, sentence 01,
             frozen split speaker actor_12 (even = female, odd = male).
    CREMA-D  1001_DFA_ANG_XX.wav -> speaker CR_001, sentence DFA,
             emotion ANG = angry. CREMA-D is not in the frozen splits.
    TESS     OAF_back_angry.wav -> frozen split speaker OAF (older) or
             YAF (younger),
             word "back" as the sentence, emotion "angry" (folder or last word).
    roleplay rp_s03_hi_distress_1.wav -> speaker, language and script, as C3
             names them. Gender and age are not in the name.

Emotion words are normalised to one small set, so the heads need one table:
neutral, calm, happy, sad, angry, fear, disgust, surprise.

No audio is read and no audio is written. Only names and paths.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from groutx import roleplay

ROOT: Path = Path(__file__).resolve().parent.parent
RAW: Path = ROOT / "data" / "raw"
MANIFEST: Path = ROOT / "data" / "manifest.csv"

COLUMNS: tuple[str, ...] = (
    "path",
    "dataset",
    "speaker_id",
    "emotion",
    "gender",
    "age_band",
    "language",
    "sentence_id",
)

# --- 1. the label words ---------------------------------------------------

# RAVDESS number -> emotion word.
RAVDESS_EMOTION: dict[str, str] = {
    "01": "neutral",
    "02": "calm",
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fear",
    "07": "disgust",
    "08": "surprise",
}

# TESS word -> emotion word. ``ps`` is the pleasant-surprise clip set.
TESS_EMOTION: dict[str, str] = {
    "angry": "angry",
    "anger": "angry",
    "disgust": "disgust",
    "fear": "fear",
    "happy": "happy",
    "happiness": "happy",
    "neutral": "neutral",
    "ps": "surprise",
    "pleasant_surprise": "surprise",
    "pleasant_surprised": "surprise",
    "sad": "sad",
    "sadness": "sad",
}

# The two TESS speakers. OAF is 64 years old, YAF is 26.
# ``OA`` is a typing slip in one file of the set (OA_bite_neutral.wav).
TESS_SPEAKER: dict[str, tuple[str, str]] = {
    "oaf": ("female", "60-69"),
    "oa": ("female", "60-69"),
    "yaf": ("female", "18-29"),
    "ya": ("female", "18-29"),
}

# Keep IDs identical to data/splits/*.csv: the frozen files name these two
# speakers OAF (older) and YAF (younger). One file is named OA_bite_neutral,
# a typing slip, and the frozen splits keep that name as OA.
TESS_SPLIT_SPEAKER: dict[str, str] = {
    "oaf": "OAF",
    "oa": "OA",
    "yaf": "YAF",
    "ya": "YAF",
}

CREMA_D_EMOTION: dict[str, str] = {
    "ANG": "angry",
    "DIS": "disgust",
    "FEA": "fear",
    "HAP": "happy",
    "NEU": "neutral",
    "SAD": "sad",
}

DATASET_IDS = {"RAVDESS", "CREMA-D", "TESS", "ROLEPLAY"}


def age_band(age: int) -> str:
    """One decade label for an exact age. 64 -> ``60-69``."""
    if age < 0:
        raise ValueError(f"age {age} is below zero")
    low = (age // 10) * 10
    return f"{low}-{low + 9}"


def relative(path: Path, root: Path = ROOT) -> str:
    """The path as the manifest keeps it: forward slashes from the repo root.

    A path outside the repo keeps its full form, so a test folder still works.
    """
    found = Path(path).resolve()
    try:
        return found.relative_to(Path(root).resolve()).as_posix()
    except ValueError:
        return found.as_posix()


# --- 2. one row per dataset -----------------------------------------------


@dataclass(frozen=True)
class Row:
    path: str
    dataset: str
    speaker_id: str
    emotion: str
    gender: str
    age_band: str
    language: str
    sentence_id: str

    def as_dict(self) -> dict[str, str]:
        return {name: str(getattr(self, name)) for name in COLUMNS}


def ravdess_row(path: Path) -> Row | None:
    """Read ``03-01-05-01-02-01-12.wav``. None if the name is not that shape.

    The last number is the actor: odd male, even female. The 5th number is the
    sentence. The 6th is the repetition; it stays out, so two takes of one
    sentence share a sentence_id.
    """
    parts = path.stem.split("-")
    if len(parts) != 7 or any(not part.isdigit() or len(part) != 2 for part in parts):
        return None
    emotion = RAVDESS_EMOTION.get(parts[2])
    if emotion is None:
        return None
    actor = int(parts[6])
    if not 1 <= actor <= 24:
        return None
    return Row(
        path=relative(path),
        dataset="RAVDESS",
        speaker_id=f"actor_{actor:02d}",
        emotion=emotion,
        gender="male" if actor % 2 else "female",
        age_band="",
        language="en",
        sentence_id=parts[4],
    )


def tess_row(path: Path) -> Row | None:
    """Read ``OAF_back_angry.wav``, with the folder as the second source.

    Some folders spell the emotion ``OAF_Fear``, and the file then says
    ``_fear`` too. The file name wins, then the folder.
    """
    parts = path.stem.split("_")
    if len(parts) < 2:
        return None
    speaker = parts[0].lower()
    if speaker not in TESS_SPEAKER:
        return None
    word = parts[1].lower()
    tail = "_".join(parts[2:]).lower()
    if not word:
        return None
    emotion = TESS_EMOTION.get(tail)
    folder = path.parent.name.lower()
    if emotion is None:
        folder_tail = folder.split("_", 1)[1] if "_" in folder else folder
        emotion = TESS_EMOTION.get(folder_tail)
    if emotion is None:
        return None
    gender, band = TESS_SPEAKER[speaker]
    return Row(
        path=relative(path),
        dataset="TESS",
        speaker_id=TESS_SPLIT_SPEAKER[speaker],
        emotion=emotion,
        gender=gender,
        age_band=band,
        language="en",
        sentence_id=word,
    )


def crema_d_row(path: Path) -> Row | None:
    """Read ``1001_DFA_ANG_XX.wav`` and map actor 1001 to frozen ID CR_001."""
    parts = path.stem.split("_")
    if (len(parts) != 4 or not parts[0].isdigit() or len(parts[0]) != 4
            or not 1001 <= int(parts[0]) <= 1091):
        return None
    emotion = CREMA_D_EMOTION.get(parts[2].upper())
    if emotion is None:
        return None
    speaker = int(parts[0]) - 1000
    return Row(
        path=relative(path),
        dataset="CREMA-D",
        speaker_id=f"CR_{speaker:03d}",
        emotion=emotion,
        gender="",
        age_band="",
        language="en",
        sentence_id=parts[1].upper(),
    )


def roleplay_row(path: Path) -> Row | None:
    """Read a C3 name. Gender and age stay blank: the name does not carry them."""
    found = roleplay.canonical(path)
    if found is None:
        return None
    speaker, language, scenario, take = found
    return Row(
        path=relative(path),
        dataset="ROLEPLAY",
        speaker_id=speaker,
        emotion=scenario,
        gender="",
        age_band="",
        language=language,
        sentence_id=f"{scenario}_{take}",
    )


PARSERS = {
    "ravdess": ravdess_row,
    "crema-d": crema_d_row,
    "tess": tess_row,
    "roleplay": roleplay_row,
}


# --- 3. scan the folders --------------------------------------------------


def clips(folder: Path) -> list[Path]:
    """Every wav under a dataset folder, in a stable order."""
    if not folder.is_dir():
        return []
    return sorted((p for p in folder.rglob("*.wav") if p.is_file()), key=lambda p: p.as_posix().lower())


def scan(raw: Path = RAW) -> tuple[list[Row], dict[str, object]]:
    """Read every dataset folder. Returns the rows and a short report."""
    rows: list[Row] = []
    per_dataset: dict[str, int] = {}
    missing: list[str] = []
    unread: list[str] = []

    for dataset, parser in PARSERS.items():
        folder = Path(raw) / dataset
        found = clips(folder)
        if not found:
            missing.append(dataset)
            continue
        kept = 0
        for path in found:
            row = parser(path)
            if row is None:
                unread.append(relative(path))
                continue
            rows.append(row)
            kept += 1
        per_dataset[dataset] = kept

    report: dict[str, object] = {
        "total": len(rows),
        "per_dataset": dict(sorted(per_dataset.items())),
        "missing": missing,
        "unread": len(unread),
    }
    return rows, report


def write_csv(rows: Iterable[Row], path: Path = MANIFEST) -> Path:
    """Write the table. The header order is the plan's column order."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(COLUMNS))
        writer.writeheader()
        for row in rows:
            writer.writerow(row.as_dict())
    return path


def check(rows: Iterable[Row]) -> list[str]:
    """Problems in the table itself. Empty list means clean."""
    out: list[str] = []
    seen: set[str] = set()
    for row in rows:
        if not row.path:
            out.append("a row has no path")
        elif row.path in seen:
            out.append(f"{row.path}: two rows for one clip")
        seen.add(row.path)
        if row.dataset not in DATASET_IDS:
            out.append(f"{row.path}: dataset {row.dataset!r} is not known")
        if row.language not in ("en", "hi"):
            out.append(f"{row.path}: language {row.language!r} is not en or hi")
        if not row.speaker_id:
            out.append(f"{row.path}: no speaker_id")
        if not row.emotion:
            out.append(f"{row.path}: no emotion")
    return out


def read_manifest(path: str | Path = MANIFEST) -> list[Row]:
    """Read rows emitted by this manifest format, rejecting schema drift."""
    with open(path, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames or ()) != COLUMNS:
            raise ValueError(f"{path}: columns must be exactly {', '.join(COLUMNS)}")
        return [Row(**{name: row[name] for name in COLUMNS}) for row in reader]


def rows_for_split(
    rows: Iterable[Row], split_path: str | Path
) -> tuple[list[Row], list[tuple[str, str]]]:
    """Select the manifest rows of one frozen split, and report what is absent.

    The shipped split files (``data/splits/*.csv``) hold one row per clip:
    ``file_name, speaker_id, pile, language, script_id``. A manifest row joins
    them when the name of its path equals ``file_name``, without regard to
    case. The returned ``missing`` pairs are ``(speaker_id, file_name)`` for
    split clips that the manifest does not hold.

    A speaker table with ``dataset`` and ``speaker`` columns is also read, and
    then joins on those two keys after uppercasing. The split file is only
    read, never written.
    """
    with open(split_path, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        header = set(reader.fieldnames or ())
        split_rows = list(reader)

    manifest_rows = list(rows)

    if "file_name" in header:
        by_name: dict[str, list[Row]] = {}
        for row in manifest_rows:
            by_name.setdefault(Path(row.path).name.casefold(), []).append(row)
        selected: list[Row] = []
        seen: set[str] = set()
        missing: list[tuple[str, str]] = []
        for split_row in split_rows:
            name = (split_row.get("file_name") or "").strip()
            if not name:
                continue
            found = by_name.get(name.casefold())
            if not found:
                missing.append(((split_row.get("speaker_id") or "").strip(), name))
                continue
            for row in found:
                key = row.path.casefold()
                if key not in seen:
                    seen.add(key)
                    selected.append(row)
        return selected, sorted(missing)

    if {"dataset", "speaker"}.issubset(header):
        wanted = {
            (row["dataset"].strip().upper(), row["speaker"].strip().upper())
            for row in split_rows if row.get("dataset") and row.get("speaker")
        }
        present = {(row.dataset.upper(), row.speaker_id.upper()) for row in manifest_rows}
        selected = [row for row in manifest_rows
                    if (row.dataset.upper(), row.speaker_id.upper()) in wanted]
        return selected, sorted(wanted - present)

    raise ValueError(f"{split_path}: needs file_name, or dataset and speaker columns")


# --- 4. command line ------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m groutx.manifest")
    parser.add_argument("--raw", default=str(RAW), help=f"the download folder (default {RAW})")
    parser.add_argument("--out", default=str(MANIFEST), help=f"the table to write (default {MANIFEST})")
    parser.add_argument("--dry-run", action="store_true", help="print the counts, write nothing")
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)

    rows, report = scan(Path(args.raw))
    problems = check(rows)
    if args.dry_run:
        report["dry_run"] = True
    else:
        report["written"] = str(write_csv(rows, Path(args.out)))
    report["problems"] = problems
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if not problems else 1


if __name__ == "__main__":
    raise SystemExit(main())
