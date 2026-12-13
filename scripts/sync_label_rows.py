"""One-off: add a label row for every clip in data/raw/roleplay that has none.

    python scripts/sync_label_rows.py                         # show what is missing
    python scripts/sync_label_rows.py --write                 # add the rows
    python scripts/sync_label_rows.py --padded a.wav --write  # mark a padded clip

A new row keeps ``outcome`` empty: a human fills that after listening.
``padded`` is ``no`` unless the file name is given to ``--padded``.

The row comes from ``groutx.labels.row_for_clip``, which reads the name the same
way the intake does. A name the intake would reject writes no row and stops the
run, so a broken name cannot put a wrong label in the sheet.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from groutx import labels  # noqa: E402  (the path above makes this import work)

CLIPS = ROOT / "data" / "raw" / "roleplay"
SHEET = ROOT / "data" / "labels" / "roleplay_labels.csv"
COLUMNS = list(labels.CLIP_COLUMNS)
ORDER = ["calm", "angry", "rising", "distress", "promise", "relative", "bad_line"]


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    write = "--write" in args

    with SHEET.open(newline="", encoding="utf-8") as handle:
        rows = [{name: (row.get(name) or "").strip() for name in COLUMNS} for row in csv.DictReader(handle)]
    have = {row["file"] for row in rows}

    padded = args[args.index("--padded") + 1 :] if "--padded" in args else []
    padded = [name for name in padded if not name.startswith("--")]
    for row in rows:
        if not row["padded"]:
            row["padded"] = "yes" if row["file"] in padded else "no"

    bad: list[str] = []
    for path in sorted(CLIPS.glob("rp_*.wav")):
        if path.name in have:
            continue
        row = labels.row_for_clip(path.name)
        if row is None:
            bad.append(path.name)
            continue
        row["padded"] = "yes" if path.name in padded else "no"
        print(f"add {path.name}")
        rows.append(row)

    def key(row: dict[str, str]) -> tuple[str, str, int]:
        order = ORDER.index(row["scenario"]) if row["scenario"] in ORDER else 99
        return row["speaker"], row["language"], order

    rows.sort(key=key)
    if write:
        with SHEET.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=COLUMNS)
            writer.writeheader()
            writer.writerows(rows)
        print(f"{len(rows)} rows in {SHEET.relative_to(ROOT)}")
    else:
        print(f"{len(rows)} rows planned; add --write")
    if bad:
        print(f"not a clip name, so no row: {', '.join(bad)}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
