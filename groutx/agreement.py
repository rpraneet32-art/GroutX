"""Second labeller agreement (C4): Krippendorff's alpha between two sheets.

    python -m groutx.agreement            # the two sheets in data/labels/
    python -m groutx.agreement --a one.csv --b two.csv

The first labeller writes ``data/labels/roleplay_segments.csv``. A second person
writes ``data/labels/roleplay_segments_b.csv`` without looking at the first
sheet. Both sheets hold the same columns::

    file, start_s, end_s, state, distress

Each person picks their own segment times, so the two sheets do not line up row
by row. This tool compares them one second at a time instead. A second of audio
takes the label of the segment that covers it, and only seconds that both people
labelled count. Then it reports alpha for ``state`` and for ``distress``.

Nominal alpha, from Krippendorff (2011)::

    alpha = 1 - Do / De

    Do = the share of seconds where the two labels differ
    De = the share of pairs that differ if the labels were spread at random

``1.0`` means the two people said the same thing every second. ``0`` means they
did no better than chance. A negative number means they agreed less than chance.

With one labeller there is nothing to compare, so the tool prints
``not attempted: single annotator`` and no number. That is the line the plan
asks for.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import Counter
from pathlib import Path

ROOT: Path = Path(__file__).resolve().parent.parent
SHEET_A: Path = ROOT / "data" / "labels" / "roleplay_segments.csv"
SHEET_B: Path = ROOT / "data" / "labels" / "roleplay_segments_b.csv"

COLUMNS: tuple[str, ...] = ("file", "start_s", "end_s", "state", "distress")
FIELDS: tuple[str, ...] = ("state", "distress")
UNIT_S: float = 1.0  # one second of audio is one unit
SINGLE: str = "not attempted: single annotator"
NO_OVERLAP: str = "not attempted: no second in common"
ONE_LABEL: str = "not attempted: one label everywhere"
INVALID: str = "not attempted: invalid segments"


# --- 1. read a sheet ------------------------------------------------------


def read_segments(path: str | Path) -> tuple[list[dict[str, str]], list[str]]:
    """The filled rows of a segment sheet, and the faults in it.

    A row with no ``start_s`` or ``end_s`` is a plan row: the second sheet
    ships with the file names filled and the labels empty, so those rows are
    skipped, not blamed.
    """
    path = Path(path)
    if not path.exists():
        return [], [f"{path}: no such file"]
    out: list[dict[str, str]] = []
    out_lines: list[int] = []
    problems: list[str] = []
    with open(path, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        header = tuple(reader.fieldnames or ())
        missing = [name for name in COLUMNS if name not in header]
        if missing:
            return [], [f"{path}: no column {', '.join(missing)}"]
        for number, row in enumerate(reader, start=2):
            cells = {name: (row.get(name) or "").strip() for name in COLUMNS}
            if not cells["start_s"] and not cells["end_s"]:
                continue  # not filled yet
            where = f"{path.name} line {number}"
            try:
                start = float(cells["start_s"])
                end = float(cells["end_s"])
            except ValueError:
                problems.append(f"{where}: start_s and end_s must be numbers")
                continue
            if not math.isfinite(start) or not math.isfinite(end):
                problems.append(f"{where}: start_s and end_s must be finite numbers")
                continue
            if end <= start:
                problems.append(f"{where}: end_s must be after start_s")
                continue
            if start < 0:
                problems.append(f"{where}: start_s is below zero")
                continue
            if not cells["file"]:
                problems.append(f"{where}: no file name")
                continue
            out.append(cells)
            out_lines.append(number)
    # One annotator cannot assign two labels to the same part of a clip.
    # Reject the sheet's overlapping rows before per-second conversion.
    by_file: dict[str, list[tuple[int, float, float]]] = {}
    for number, row in zip(out_lines, out):
        by_file.setdefault(Path(row["file"]).name, []).append(
            (number, float(row["start_s"]), float(row["end_s"]))
        )
    for name, spans in by_file.items():
        spans.sort(key=lambda span: (span[1], span[2]))
        for index, (number, start, end) in enumerate(spans):
            for other_number, other_start, other_end in spans[index + 1 :]:
                if other_start >= end:
                    break
                if max(start, other_start) < min(end, other_end):
                    problems.append(
                        f"{path.name}: overlapping segments for {name} "
                        f"(rows {number} and {other_number})"
                    )
    return out, problems


def per_second(rows: list[dict[str, str]]) -> dict[str, dict[int, dict[str, str]]]:
    """Second of each clip -> the labels of the segment that covers it.

    The segment covers ``[start_s, end_s)``: a segment from 0 to 3 covers the
    seconds 0, 1 and 2.

    Two rows that meet at a time inside a second, such as 28.645, both touch
    that second. The second then takes the row that covers more of it, so a cut
    that is not on a whole second is not a fault. Only rows that truly overlap,
    with a shared length above zero, are a fault.
    """
    out: dict[str, dict[int, dict[str, str]]] = {}
    spans: dict[str, dict[int, tuple[float, float]]] = {}
    for row in rows:
        start = float(row["start_s"])
        end = float(row["end_s"])
        first = int(math.floor(start / UNIT_S))
        last = int(math.ceil(end / UNIT_S))
        name = Path(row["file"]).name
        clip = out.setdefault(name, {})
        clip_spans = spans.setdefault(name, {})
        for second in range(first, last):
            share = min(end, (second + 1) * UNIT_S) - max(start, second * UNIT_S)
            if second in clip:
                held_start, held_end = clip_spans[second]
                if min(end, held_end) - max(start, held_start) > 1e-9:
                    raise ValueError(
                        f"overlapping segment coverage for {name} at second {second}"
                    )
                held_share = min(held_end, (second + 1) * UNIT_S) - max(
                    held_start, second * UNIT_S
                )
                if share <= held_share:
                    continue
            clip[second] = row
            clip_spans[second] = (start, end)
    return out


# --- 2. alpha ------------------------------------------------------------


def alpha(pairs: list[tuple[str, str]]) -> float | None:
    """Nominal alpha for two coders on units they both labelled.

    A unit is one second. ``pairs`` holds the two labels of every shared unit.
    Returns None when the number cannot be computed: no units, or one label
    everywhere, where the chance agreement is 1 and the ratio is undefined.
    """
    units = [(first, second) for first, second in pairs if first and second]
    if not units:
        return None
    observed = sum(1 for first, second in units if first != second) / len(units)
    total = 2 * len(units)
    counts = Counter(label for pair in units for label in pair)
    expected = sum(count * (total - count) for count in counts.values()) / (total * (total - 1))
    if expected == 0:
        return None
    return 1.0 - (observed / expected)


def compare(
    sheet_a: str | Path = SHEET_A, sheet_b: str | Path = SHEET_B
) -> dict[str, object]:
    """Read both sheets and report alpha for each field."""
    rows_a, problems_a = read_segments(sheet_a)
    rows_b, problems_b = read_segments(sheet_b)
    problems = problems_a + problems_b
    seconds_a: dict[str, dict[int, dict[str, str]]] = {}
    seconds_b: dict[str, dict[int, dict[str, str]]] = {}
    if not problems:
        try:
            seconds_a = per_second(rows_a)
            seconds_b = per_second(rows_b)
        except ValueError as exc:
            problems.append(str(exc))

    shared = sorted(
        (clip, second)
        for clip in set(seconds_a) & set(seconds_b)
        for second in set(seconds_a[clip]) & set(seconds_b[clip])
    )
    report: dict[str, object] = {
        "shared_seconds": len(shared),
        "segments_a": len(rows_a),
        "segments_b": len(rows_b),
        "by_field": {},
        "problems": problems,
    }
    measured: dict[str, bool] = {}
    for field in FIELDS:
        pairs = [(seconds_a[clip][sec][field], seconds_b[clip][sec][field]) for clip, sec in shared]
        value = alpha(pairs)
        measured[field] = value is not None
        agree = sum(1 for first, second in pairs if first and second and first == second)
        both = sum(1 for first, second in pairs if first and second)
        report["by_field"][field] = {
            "alpha": None if value is None else round(value, 3),
            "units": both,
            "agree": agree,
            "share": round(agree / both, 3) if both else None,
        }

    if problems:
        status = INVALID
    elif not rows_b:
        status = SINGLE
    elif not shared:
        status = NO_OVERLAP
    elif not measured["state"]:
        status = ONE_LABEL
    else:
        status = "measured"
    report["status"] = status
    report["alpha"] = (
        report["by_field"]["state"]["alpha"] if status == "measured" else None
    )
    return report


# --- 3. command line ----------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m groutx.agreement")
    parser.add_argument("--a", default=str(SHEET_A), help=f"the first sheet (default {SHEET_A})")
    parser.add_argument("--b", default=str(SHEET_B), help=f"the second sheet (default {SHEET_B})")
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)

    report = compare(args.a, args.b)
    if report["status"] != "measured":
        report["line"] = f"alpha {report['status']}"
    else:
        report["line"] = f"alpha = {report['alpha']:.3f} on {report['shared_seconds']} shared seconds"
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(report["line"])
    return 0 if not report["problems"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
