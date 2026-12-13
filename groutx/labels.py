"""Role-play labels (C4): read the label sheet and find what is missing.

    python -m groutx.labels                                  # check both sheets
    python -m groutx.labels --clips some.csv --segments some.csv

The label sheet has one row per clip: file, speaker, language, scenario,
needs_human, padded, outcome. ``padded`` is ``yes`` when the intake filled the
rest of a short clip with static. The segment sheet has one row per moment
inside a clip: file, start_s, end_s, state, distress. The tool only reads and
checks. It never changes the labels, because a person must make them.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Iterable

from groutx import roleplay

ROOT: Path = Path(__file__).resolve().parent.parent
CLIPS: Path = ROOT / "data" / "labels" / "roleplay_labels.csv"
SEGMENTS: Path = ROOT / "data" / "labels" / "roleplay_segments.csv"

SCENARIOS: frozenset[str] = frozenset(
    {
        "calm",
        "angry",
        "rising",
        "distress",
        "promise",
        "relative",
        "bad_line",
    }
)
OUTCOMES: frozenset[str] = frozenset({"kept", "cancelled", "complaint", "abrupt_end"})
LANGUAGES: frozenset[str] = frozenset({"en", "hi"})
CLIP_COLUMNS: tuple[str, ...] = (
    "file",
    "speaker",
    "language",
    "scenario",
    "needs_human",
    "padded",
    "outcome",
)
SEGMENT_COLUMNS: tuple[str, ...] = ("file", "start_s", "end_s", "state", "distress")


def read_rows(path: str | Path, columns: tuple[str, ...]) -> tuple[list[dict[str, str]], list[str]]:
    """Read a CSV sheet. Returns the rows and the problems with the sheet itself."""
    path = Path(path)
    if not path.exists():
        return [], [f"{path}: no such file"]
    with open(path, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        header = tuple(reader.fieldnames or ())
        missing = [name for name in columns if name not in header]
        if missing:
            return [], [f"{path}: no column {', '.join(missing)}"]
        rows = [{name: (row.get(name) or "").strip() for name in columns} for row in reader]
    return rows, []


def row_for_clip(name: str | Path) -> dict[str, str] | None:
    """The label row for one clip name, or None if the name is not the guide's.

    The name is read from the right, so ``rp_s03_en_bad_line_1.wav`` keeps its
    two-word scenario. A name that the intake would not accept gets no row: it
    is better to stop than to write a label that the checker then rejects.
    """
    found = roleplay.canonical(Path(str(name)))
    if found is None:
        return None
    speaker, language, scenario, _take = found
    if not roleplay.allowed(speaker, scenario):
        return None  # relative and bad_line come from s03 only
    if scenario in roleplay.EXTRAS and language != "en":
        return None  # the two extras are English only
    return {
        "file": Path(str(name)).name,
        "speaker": speaker,
        "language": language,
        "scenario": scenario,
        "needs_human": roleplay.needs_human(scenario),
        "padded": "no",
        "outcome": "",
    }


def clip_problems(rows: Iterable[dict[str, str]]) -> list[str]:
    """Every row-level problem in the clip sheet."""
    out: list[str] = []
    seen: set[str] = set()
    for row in rows:
        name = row["file"]
        where = name or "(no file name)"
        if not name:
            out.append("a row has no file name")
        elif name in seen:
            out.append(f"{where}: two rows for one clip")
        seen.add(name)
        if row["language"] not in LANGUAGES:
            out.append(f"{where}: language {row['language']!r} is not en or hi")
        if row["scenario"] not in SCENARIOS:
            out.append(f"{where}: scenario {row['scenario']!r} is not one the guide knows")
        if row["needs_human"] not in ("yes", "no"):
            out.append(f"{where}: needs_human must be yes or no")
        if row["padded"] not in ("yes", "no"):
            out.append(f"{where}: padded must be yes or no")
        if row["scenario"] in ("rising", "distress") and row["needs_human"] != "yes":
            out.append(f"{where}: {row['scenario']} needs a human in the guide")
        if row["outcome"] and row["outcome"] not in OUTCOMES:
            out.append(f"{where}: outcome {row['outcome']!r} is not one of {', '.join(sorted(OUTCOMES))}")
    return out


def segment_problems(rows: Iterable[dict[str, str]], clips: Iterable[dict[str, str]] | None = None) -> list[str]:
    """Every row-level problem in the segment sheet."""
    out: list[str] = []
    known = {row["file"] for row in clips} if clips is not None else None
    for row in rows:
        where = f"{row['file']} @ {row['start_s']}"
        try:
            start = float(row["start_s"])
            end = float(row["end_s"])
        except ValueError:
            out.append(f"{where}: start_s and end_s must be numbers")
            continue
        if start < 0:
            out.append(f"{where}: start_s is below zero")
        if end <= start:
            out.append(f"{where}: end_s must be after start_s")
        if row["distress"] not in ("0", "1"):
            out.append(f"{where}: distress must be 0 or 1")
        if known is not None and row["file"] not in known:
            out.append(f"{where}: this clip has no row in the clip sheet")
    return out


def gaps(clips: Iterable[dict[str, str]], files: Iterable[str]) -> list[str]:
    """Clips on disk with no row in the label sheet."""
    known = {row["file"] for row in clips}
    return sorted(name for name in files if Path(name).name not in known)


def summary(clips: list[dict[str, str]], segments: list[dict[str, str]]) -> dict[str, object]:
    """Counts a reader can check against the corpus."""
    per_speaker: dict[str, int] = {}
    for row in clips:
        per_speaker[row["speaker"]] = per_speaker.get(row["speaker"], 0) + 1
    return {
        "clips": len(clips),
        "segments": len(segments),
        "per_speaker": dict(sorted(per_speaker.items())),
        "labelled": sum(1 for row in clips if row["outcome"]),
        "needs_human": sum(1 for row in clips if row["needs_human"] == "yes"),
        "padded": sum(1 for row in clips if row["padded"] == "yes"),
    }


def check(
    clips_path: str | Path = CLIPS,
    segments_path: str | Path = SEGMENTS,
    files: Iterable[str] | None = None,
) -> dict[str, object]:
    """Read both sheets and report every problem."""
    clips, clip_read = read_rows(clips_path, CLIP_COLUMNS)
    segments, segment_read = read_rows(segments_path, SEGMENT_COLUMNS)
    problems = clip_read + segment_read + clip_problems(clips) + segment_problems(segments, clips)
    if files is not None:
        problems += [f"{name}: no row in the clip sheet" for name in gaps(clips, files)]
    out: dict[str, object] = {"summary": summary(clips, segments), "problems": problems}
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m groutx.labels")
    parser.add_argument("--clips", default=str(CLIPS), help="the clip label sheet")
    parser.add_argument("--segments", default=str(SEGMENTS), help="the segment label sheet")
    parser.add_argument("--files", nargs="*", help="clip files on disk that must have a row")
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    report = check(args.clips, args.segments, args.files)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if not report["problems"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
