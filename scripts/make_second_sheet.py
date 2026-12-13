"""One-off: write the second labeller's sheet from the clip sheet.

    python scripts/make_second_sheet.py            # show the plan
    python scripts/make_second_sheet.py --write    # write the sheet

The second labeller should not see the first labeller's rows, so this script
reads only the clip sheet's file names, never the segments. It gives six clips
per speaker, which is 36 clips and about 108 segments at three segments a clip.

The order comes from a hash of the file name, so it is the same on any machine
and it does not favour English or Hindi, calm or distress. The rows go in with
the file name filled and the four label cells empty, so the person has a
checklist to work down.
"""

from __future__ import annotations

import csv
import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CLIPS = ROOT / "data" / "labels" / "roleplay_labels.csv"
SHEET = ROOT / "data" / "labels" / "roleplay_segments_b.csv"
COLUMNS = ["file", "start_s", "end_s", "state", "distress"]
PER_SPEAKER = 6
SEGMENTS_PER_CLIP = 3


def rank(name: str) -> str:
    """A stable order that does not follow the alphabet."""
    return hashlib.sha256(f"second:{name}".encode("utf-8")).hexdigest()


def chosen() -> list[str]:
    """Six clip names per speaker, sorted."""
    with CLIPS.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    by_speaker: dict[str, list[str]] = {}
    for row in rows:
        by_speaker.setdefault(row["speaker"], []).append(row["file"])
    picked: list[str] = []
    for speaker, names in sorted(by_speaker.items()):
        picked.extend(sorted(names, key=rank)[:PER_SPEAKER])
    return sorted(picked)


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    write = "--write" in args
    names = chosen()
    print(f"{len(names)} clips, about {len(names) * SEGMENTS_PER_CLIP} segments")
    for name in names:
        print(f"  {name}")
    if write:
        with SHEET.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=COLUMNS)
            writer.writeheader()
            for name in names:
                writer.writerow({"file": name, "start_s": "", "end_s": "", "state": "", "distress": ""})
        print(f"wrote {SHEET.relative_to(ROOT)}")
    else:
        print("add --write to write the sheet")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
