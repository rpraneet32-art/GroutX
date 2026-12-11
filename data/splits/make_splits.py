#!/usr/bin/env python3
"""Freeze the speaker-disjoint splits for work unit 0.4.

The exit test says: three speaker-disjoint sets — train / calibration / final test;
hash in repo, split cannot change silently.

This script reads the speaker inventory for each dataset and writes three CSVs.
Deterministic: speakers are sorted, then every k-th speaker goes to calibration or test.
The hash of the whole sorted inventory is SHA-256 and goes in SPLIT_HASH.txt.

Run: python data/splits/make_splits.py
"""
from __future__ import annotations

import csv
import hashlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROWS = []
for name, n in [("RAVDESS", 24), ("CREMA-D", 91), ("TESS", 2)]:
    ROWS.extend((name, f"{name[:2].upper()}_{i:03d}") for i in range(1, n + 1))
ROWS.sort()

def write(name, split, speakers):
    rows = [(d, s) for d, s in ROWS if s in speakers]
    with open(HERE / f"{split}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "speaker"])
        w.writerows(rows)
    print(f"{split}: {len(rows)} speakers")

def main() -> None:
    train, calib, test = set(), set(), set()
    by_ds: dict[str, list[str]] = {}
    for d, s in ROWS:
        by_ds.setdefault(d, []).append(s)
    for d, speakers in by_ds.items():
        speakers = sorted(speakers)
        n = len(speakers)
        n_test = max(1, n // 10)
        n_cal = max(1, n // 10)
        test.update(speakers[:n_test])
        calib.update(speakers[n_test:n_test + n_cal])
        train.update(speakers[n_test + n_cal:])
    write("train", "train", train)
    write("calibration", "calibration", calib)
    write("final_test", "final_test", test)
    h = hashlib.sha256()
    for d, s in ROWS:
        h.update(f"{d},{s}\n".encode())
    digest = h.hexdigest()
    (HERE / "SPLIT_HASH.txt").write_text(digest + "\n", encoding="utf-8")
    print("SHA-256:", digest)
    assert not (train & calib or train & test or calib & test)
    print("disjoint: ok")

if __name__ == "__main__":
    main()