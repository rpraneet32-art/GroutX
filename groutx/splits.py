"""Speaker-disjoint splits (C5): three piles, and no speaker in two of them.

    python -m groutx.splits            # show the plan, write nothing
    python -m groutx.splits --write    # write data/splits/*.csv and the hash
    python -m groutx.splits --check    # read the files back and look for a fault

A pile is a set of speakers, not a set of clips. A clip goes where its speaker
goes, so a voice never sits in train and in the final test at once.

The input is data/manifest.csv, so the speaker ids are the real ones the
recordings carry: ``actor_01`` ... ``actor_24`` from RAVDESS, ``OAF`` and ``YAF``
from TESS, and ``s01`` ... ``s06`` from our own role-play clips.

Two rules decide a pile:

    TESS has two speakers and both are women. The README puts them in train and
    says the pile is one sex wide. The split cannot fix that; it only records it.

    Every other dataset gives 20 % of its speakers to calibration and 20 % to the
    final test. A set of four or more speakers gives at least two to each of those
    two piles, so a small set is still measured on more than one voice. The order
    comes from the SHA-256 of ``dataset:speaker``, not from the name, so
    ``actor_01`` does not land in the same pile every time.

The piles are frozen by a hash in ``data/splits/SPLIT_HASH.txt``. The hash covers
each speaker and its pile, so a silent change fails the check.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path
from typing import Iterable

ROOT: Path = Path(__file__).resolve().parent.parent
MANIFEST: Path = ROOT / "data" / "manifest.csv"
OUT_DIR: Path = ROOT / "data" / "splits"

SPLITS: tuple[str, ...] = ("train", "calibration", "final_test")
CALIBRATION_SHARE: float = 0.2
FINAL_TEST_SHARE: float = 0.2
SMALL_SET_FLOOR: int = 2  # a set of 4 or more gives 2 speakers to each test pile
MIN_PER_PILE: int = 3  # the README asks for 3 speakers in every pile
PINNED: dict[str, str] = {"tess": "train"}  # two speakers, one sex: see above

Key = tuple[str, str]  # (dataset, speaker_id)


# --- 1. read the manifest -------------------------------------------------


def read_manifest(path: str | Path = MANIFEST) -> list[Key]:
    """Every ``(dataset, speaker_id)`` in the table, one per clip.

    A clip with no speaker is a problem for C2, not for the split, so it
    is left out here.
    """
    path = Path(path)
    with open(path, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        header = tuple(reader.fieldnames or ())
        missing = [name for name in ("dataset", "speaker_id") if name not in header]
        if missing:
            raise ValueError(f"{path}: no column {', '.join(missing)}")
        return [
            ((row.get("dataset") or "").strip(), (row.get("speaker_id") or "").strip())
            for row in reader
            if (row.get("speaker_id") or "").strip()
        ]


def speakers(pairs: Iterable[Key]) -> list[Key]:
    """The speakers of a manifest, sorted."""
    return sorted(set(pairs))


# --- 2. put each speaker in one pile -------------------------------------


def rank(key: Key) -> str:
    """The order of a speaker inside its dataset: a hash, not a name."""
    return hashlib.sha256(f"{key[0]}:{key[1]}".encode("utf-8")).hexdigest()


def assign(keys: Iterable[Key]) -> dict[Key, str]:
    """One pile per speaker. Same input, same piles, on any machine."""
    by_dataset: dict[str, list[Key]] = {}
    for key in sorted(set(keys)):
        by_dataset.setdefault(key[0], []).append(key)

    out: dict[Key, str] = {}
    for dataset, group in sorted(by_dataset.items()):
        if dataset in PINNED:
            for key in group:
                out[key] = PINNED[dataset]
            continue
        ordered = sorted(group, key=rank)
        n = len(ordered)
        n_test = max(1, round(n * FINAL_TEST_SHARE))
        n_cal = max(1, round(n * CALIBRATION_SHARE))
        if n >= 2 * SMALL_SET_FLOOR:
            n_test = max(SMALL_SET_FLOOR, n_test)
            n_cal = max(SMALL_SET_FLOOR, n_cal)
        n_test = min(n_test, max(1, n - 2))  # leave a speaker for train and calibration
        n_cal = min(n_cal, max(1, n - n_test - 1))
        for i, key in enumerate(ordered):
            if i < n_test:
                out[key] = "final_test"
            elif i < n_test + n_cal:
                out[key] = "calibration"
            else:
                out[key] = "train"
    return out


def digest(assignation: dict[Key, str]) -> str:
    """The hash that freezes the piles: one line per speaker and its pile."""
    lines = [f"{dataset},{speaker},{pile}\n" for (dataset, speaker), pile in sorted(assignation.items())]
    return hashlib.sha256("".join(lines).encode("utf-8")).hexdigest()


# --- 3. write and read the files ----------------------------------------


def write(assignation: dict[Key, str], out_dir: str | Path = OUT_DIR) -> dict[str, object]:
    """Write one CSV per pile and the hash. Returns a short report."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for pile in SPLITS:
        rows = sorted(key for key, where in assignation.items() if where == pile)
        with open(out_dir / f"{pile}.csv", "w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["dataset", "speaker"])
            writer.writerows(rows)
    frozen = digest(assignation)
    (out_dir / "SPLIT_HASH.txt").write_text(frozen + "\n", encoding="utf-8")
    return {"folder": str(out_dir), "hash": frozen, "piles": pile_counts(assignation)}


def read_split(path: str | Path) -> set[Key]:
    """The speakers of one pile."""
    with open(path, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        header = tuple(reader.fieldnames or ())
        missing = [name for name in ("dataset", "speaker") if name not in header]
        if missing:
            raise ValueError(f"{path}: no column {', '.join(missing)}")
        return {
            ((row["dataset"] or "").strip(), (row["speaker"] or "").strip())
            for row in reader
            if (row.get("speaker") or "").strip()
        }


def read_splits(out_dir: str | Path = OUT_DIR) -> dict[str, set[Key]]:
    """All three piles."""
    out_dir = Path(out_dir)
    return {pile: read_split(out_dir / f"{pile}.csv") for pile in SPLITS}


def pile_counts(assignation: dict[Key, str]) -> dict[str, dict[str, int]]:
    """Speakers and clips per pile, and speakers per dataset and pile."""
    out: dict[str, dict[str, int]] = {}
    for pile in SPLITS:
        members = [key for key, where in assignation.items() if where == pile]
        out[pile] = {
            "speakers": len(set(members)),
            "clips": len(members),
        }
    return out


def per_dataset(assignation: dict[Key, str]) -> dict[str, dict[str, int]]:
    """Speakers per dataset and pile. A reader can see a thin pile here."""
    out: dict[str, dict[str, int]] = {}
    for (dataset, _speaker), pile in sorted(assignation.items()):
        entry = out.setdefault(dataset, {name: 0 for name in SPLITS})
        entry[pile] = entry.get(pile, 0) + 1
    return out


def problems(
    piles: dict[str, set[Key]],
    known: Iterable[Key] | None = None,
    frozen: str | None = None,
) -> list[str]:
    """Every fault in a set of piles. An empty list means the split is sound."""
    out: list[str] = []
    names = sorted(piles)
    for i, first in enumerate(names):
        for second in names[i + 1 :]:
            both = piles[first] & piles[second]
            if both:
                names_both = ", ".join(f"{d} {s}" for d, s in sorted(both))
                out.append(f"{names_both}: in {first} and in {second}")
    for pile in names:
        if len(piles[pile]) < MIN_PER_PILE:
            out.append(f"{pile} has {len(piles[pile])} speakers; the README asks for {MIN_PER_PILE}")
    if known is not None:
        everywhere = set().union(*piles.values()) if piles else set()
        for key in sorted(set(known) - everywhere):
            out.append(f"{key[0]} {key[1]}: in no pile")
        for key in sorted(everywhere - set(known)):
            out.append(f"{key[0]} {key[1]}: in a pile but not in the manifest")
    if frozen is not None:
        found = digest({key: pile for pile, keys in piles.items() for key in keys})
        if found != frozen:
            out.append("the piles do not match SPLIT_HASH.txt, so they changed after they were frozen")
    return out


def check(
    out_dir: str | Path = OUT_DIR,
    manifest: str | Path = MANIFEST,
    frozen: str | None = None,
) -> dict[str, object]:
    """Read the three files back, with the hash, and report every fault."""
    out_dir = Path(out_dir)
    if frozen is None:
        hash_path = out_dir / "SPLIT_HASH.txt"
        frozen = hash_path.read_text(encoding="utf-8").strip() if hash_path.exists() else None
    piles = read_splits(out_dir)
    known = read_manifest(manifest) if Path(manifest).exists() else None
    assignation = {key: pile for pile, keys in piles.items() for key in keys}
    report: dict[str, object] = {
        "piles": pile_counts(assignation),
        "per_dataset": per_dataset(assignation),
        "hash": frozen,
        "problems": problems(piles, known, frozen),
    }
    return report


# --- 4. command line ----------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m groutx.splits")
    parser.add_argument("--manifest", default=str(MANIFEST), help=f"the table to read (default {MANIFEST})")
    parser.add_argument("--out", default=str(OUT_DIR), help=f"the folder to write (default {OUT_DIR})")
    parser.add_argument("--write", action="store_true", help="write the three CSVs and the hash")
    parser.add_argument("--check", action="store_true", help="check the files on disk")
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)

    if args.check:
        report = check(args.out, args.manifest)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0 if not report["problems"] else 1

    assignation = assign(read_manifest(args.manifest))
    report: dict[str, object] = {
        "piles": pile_counts(assignation),
        "per_dataset": per_dataset(assignation),
        "hash": digest(assignation),
    }
    if args.write:
        report["written"] = write(assignation, args.out)
        piles = read_splits(args.out)
        report["problems"] = problems(piles, read_manifest(args.manifest), digest(assignation))
    else:
        report["dry_run"] = True
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if not report.get("problems") else 1


if __name__ == "__main__":
    raise SystemExit(main())
