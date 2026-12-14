"""Role-play labels (C4): read the label sheet and find what is missing.

    python -m groutx.labels                                  # check both sheets
    python -m groutx.labels --clips some.csv --segments some.csv
    python -m groutx.labels --audacity labels.txt --clip rp_s01_en_calm_1.wav

The label sheet has one row per clip: file, speaker, language, scenario,
needs_human, padded, outcome. ``padded`` is ``yes`` when the intake filled the
rest of a short clip with static. The segment sheet has one row per moment
inside a clip: file, start_s, end_s, state, distress, arousal, valence.

``arousal`` and ``valence`` are the two targets that A7 fits. Both run from
-1.0 to 1.0 and both may be empty: an empty cell means C has not marked that
segment yet. The check stops a value outside the range, because a window that
takes such a value would train a head on a number the schema rejects.

The tool never makes up a label: a person listens and marks the segments. The
``--audacity`` option is the one writer. It reads the label export from
Audacity (Ctrl+B marks a segment, then File > Export > Export Labels) and puts
those rows in the segment sheet, with the same checks as the reader.

A label name in Audacity is the state, and the distress flag may follow it:
``calm``, ``distress 1``, ``rising 0``. A name with no flag counts as 0.
"""

from __future__ import annotations

import argparse
import csv
import difflib
import json
import re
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
SEGMENT_COLUMNS: tuple[str, ...] = (
    "file",
    "start_s",
    "end_s",
    "state",
    "distress",
    "arousal",
    "valence",
)
RATING_COLUMNS: tuple[str, ...] = ("arousal", "valence")  # the two names in the sheet
RATING_RANGE: tuple[float, float] = (-1.0, 1.0)  # the schema range for either one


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
        if row["outcome"] and row["outcome"].lower() not in OUTCOMES:
            close = difflib.get_close_matches(row["outcome"].lower(), sorted(OUTCOMES), n=1)
            hint = f", did you mean {close[0]}?" if close else ""
            out.append(
                f"{where}: outcome {row['outcome']!r} is not one of "
                f"{', '.join(sorted(OUTCOMES))}{hint}"
            )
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
        if row["state"] not in SCENARIOS:
            close = difflib.get_close_matches(row["state"], sorted(SCENARIOS), n=1)
            hint = f", did you mean {close[0]}?" if close else ""
            out.append(f"{where}: state {row['state']!r} is not one the guide lists{hint}")
        for name in RATING_COLUMNS:
            out += rating_problems(where, name, row.get(name, ""))
        if known is not None and row["file"] not in known:
            out.append(f"{where}: this clip has no row in the clip sheet")
    return out


def rating_problems(where: str, name: str, value: str) -> list[str]:
    """Check one arousal or valence cell. An empty cell is not a fault."""
    low, high = RATING_RANGE
    if not value:
        return []
    try:
        number = float(value)
    except ValueError:
        return [f"{where}: {name} must be a number from {low} to {high}, not {value!r}"]
    if not low <= number <= high:
        return [f"{where}: {name} {value} is outside {low} to {high}"]
    return []


def gaps(clips: Iterable[dict[str, str]], files: Iterable[str]) -> list[str]:
    """Clips on disk with no row in the label sheet."""
    known = {row["file"] for row in clips}
    return sorted(name for name in files if Path(name).name not in known)


# --- the Audacity import --------------------------------------------------

STATE_NAME = re.compile(r"^[A-Za-z][A-Za-z_]*$")
STATE_HINT = "calm, angry, rising, distress, promise, relative or bad_line"


def read_audacity(path: str | Path) -> tuple[list[dict[str, str]], list[str]]:
    """Read an Audacity label export. Returns the rows and the faults.

    Audacity writes one line per label: start, end and name, with a tab between
    them. A name may carry the distress flag as its last word: ``distress 1``.
    A name with no flag counts as 0. The file name is filled in by the caller.
    """
    path = Path(path)
    if not path.exists():
        return [], [f"{path}: no such file"]
    rows: list[dict[str, str]] = []
    problems: list[str] = []
    for number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), start=1):
        if not line.strip():
            continue
        where = f"{path.name} line {number}"
        parts = line.split("\t")
        if len(parts) < 3 or not parts[2].strip():
            problems.append(f"{where}: needs a tab between start, end and name")
            continue
        try:
            start = float(parts[0])
            end = float(parts[1])
        except ValueError:
            problems.append(f"{where}: start and end must be numbers")
            continue
        if end <= start:
            problems.append(f"{where}: end must be after start")
            continue
        words = parts[2].strip().split()
        distress = "0"
        if len(words) > 1 and words[-1].isdigit():
            distress = words[-1]
            words = words[:-1]
            if distress not in ("0", "1"):
                problems.append(f"{where}: distress must be 0 or 1, not {distress}")
                continue
        state = "_".join(words).lower()
        if not state or not STATE_NAME.match(state):
            problems.append(f"{where}: the name must be the state, such as {STATE_HINT}")
            continue
        if state not in SCENARIOS:
            close = difflib.get_close_matches(state, sorted(SCENARIOS), n=1)
            hint = f", did you mean {close[0]}?" if close else ""
            problems.append(f"{where}: {state!r} is not one the guide lists{hint}")
            continue
        rows.append(
            {
                "file": "",
                "start_s": f"{start:.3f}",
                "end_s": f"{end:.3f}",
                "state": state,
                "distress": distress,
                "arousal": "",
                "valence": "",
            }
        )
    return rows, problems


def rows_from_audacity(path: str | Path, clip: str) -> tuple[list[dict[str, str]], list[str]]:
    """The segment rows for one clip, ready for the sheet.

    A second label may not start inside the one before it: two states for one
    second would make the agreement script pick one at random.
    """
    rows, problems = read_audacity(path)
    for row in rows:
        row["file"] = Path(str(clip)).name
    rows.sort(key=lambda row: float(row["start_s"]))
    for before, after in zip(rows, rows[1:]):
        if float(after["start_s"]) < float(before["end_s"]):
            problems.append(
                f"{before['file']}: the label at {after['start_s']} starts inside the one at {before['start_s']}"
            )
    return rows, problems


def _span(row: dict[str, str]) -> tuple[float, float] | None:
    """The start and end of a segment in milliseconds, so ``0`` matches ``0.000``."""
    try:
        return (round(float(row["start_s"]), 3), round(float(row["end_s"]), 3))
    except (KeyError, ValueError):
        return None


def import_segments(
    audacity_path: str | Path,
    clip: str,
    sheet: str | Path = SEGMENTS,
    write: bool = False,
) -> dict[str, object]:
    """Put one Audacity export into the segment sheet.

    The rows of this clip replace any rows it had, so a second export does not
    leave two sets behind. Every other clip keeps its rows.
    """
    rows, problems = rows_from_audacity(audacity_path, clip)
    report: dict[str, object] = {"clip": Path(str(clip)).name, "rows": len(rows), "problems": problems}
    if not rows or not write:
        return report
    existing, read_problems = read_rows(sheet, SEGMENT_COLUMNS)
    if read_problems:
        report["problems"] = problems + read_problems  # type: ignore[operator]
        return report
    kept = [row for row in existing if row["file"] != Path(str(clip)).name]
    # A re-import must not lose a mark C already made: a row with the same start
    # and end keeps its arousal and valence.
    marked = {
        _span(row): row for row in existing if row["file"] == Path(str(clip)).name
    }
    for row in rows:
        before = marked.get(_span(row))
        if before:
            row["arousal"] = before.get("arousal", "")
            row["valence"] = before.get("valence", "")
    everything = kept + rows
    everything.sort(key=lambda row: (row["file"], float(row["start_s"])))
    with open(sheet, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(SEGMENT_COLUMNS))
        writer.writeheader()
        writer.writerows(everything)
    report["written"] = str(sheet)
    report["rows_in_sheet"] = len(everything)
    report["replaced"] = len(existing) - len(kept)
    return report


# --- seconds that no segment covers ---------------------------------------


def covered(rows: Iterable[dict[str, str]]) -> list[tuple[float, float]]:
    """The stretches of one clip that its segments cover, with overlaps merged.

    Merging keeps two labels that touch or overlap from counting one second
    twice when the covered time is added up.
    """
    spans = sorted((float(row["start_s"]), float(row["end_s"])) for row in rows)
    merged: list[list[float]] = []
    for start, end in spans:
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return [(start, end) for start, end in merged]


def clip_durations(folder: str | Path) -> dict[str, float]:
    """The length of every WAV in a folder, by file name."""
    import soundfile as sf

    out: dict[str, float] = {}
    for path in sorted(Path(folder).glob("*.wav")):
        info = sf.info(str(path))
        if info.samplerate:
            out[path.name] = round(info.frames / info.samplerate, 2)
    return out


def uncovered(
    segments: Iterable[dict[str, str]], durations: dict[str, float]
) -> list[dict[str, object]]:
    """Seconds of each clip that no segment covers. Only the clips with a gap.

    A second that nobody labelled is a second the agreement script cannot use,
    so a short report here shows a label job that is not finished.
    """
    by_clip: dict[str, list[dict[str, str]]] = {}
    for row in segments:
        by_clip.setdefault(row["file"], []).append(row)
    out: list[dict[str, object]] = []
    for name, seconds in sorted(durations.items()):
        inside = sum(
            max(0.0, min(end, seconds) - max(start, 0.0))
            for start, end in covered(by_clip.get(name, []))
        )
        missing = seconds - inside
        if missing > 0.01:
            out.append(
                {"file": name, "clip_s": round(seconds, 2), "uncovered_s": round(missing, 2)}
            )
    return out


def progress(
    clips: Iterable[dict[str, str]], segments: Iterable[dict[str, str]]
) -> list[dict[str, object]]:
    """One line per clip: does it have segment rows, and does it have an outcome?

    A clip is done when it has both. The segment count is there so a half-marked
    clip is visible: two stretches of three is not a finished clip.
    """
    counted: dict[str, int] = {}
    for row in segments:
        counted[row["file"]] = counted.get(row["file"], 0) + 1
    out: list[dict[str, object]] = []
    for row in sorted(clips, key=lambda item: item["file"]):
        count = counted.get(row["file"], 0)
        outcome = row["outcome"]
        out.append(
            {
                "file": row["file"],
                "segments": count,
                "outcome": outcome,
                "done": "yes" if count and outcome else "no",
            }
        )
    return out


def progress_summary(rows: Iterable[dict[str, object]]) -> dict[str, int]:
    """How many clips have segments, have an outcome, and have both."""
    rows = list(rows)
    return {
        "clips": len(rows),
        "with_segments": sum(1 for row in rows if row["segments"]),
        "with_outcome": sum(1 for row in rows if row["outcome"]),
        "done": sum(1 for row in rows if row["done"] == "yes"),
    }


def summary(clips: list[dict[str, str]], segments: list[dict[str, str]]) -> dict[str, object]:
    """Counts a reader can check against the corpus."""
    per_speaker: dict[str, int] = {}
    for row in clips:
        per_speaker[row["speaker"]] = per_speaker.get(row["speaker"], 0) + 1
    return {
        "clips": len(clips),
        "segments": len(segments),
        "per_speaker": dict(sorted(per_speaker.items())),
        "segments_with_arousal": sum(1 for row in segments if row.get("arousal")),
        "segments_with_valence": sum(1 for row in segments if row.get("valence")),
        "labelled": sum(1 for row in clips if row["outcome"]),
        "no_outcome": sum(1 for row in clips if not row["outcome"]),
        "needs_human": sum(1 for row in clips if row["needs_human"] == "yes"),
        "padded": sum(1 for row in clips if row["padded"] == "yes"),
    }


def check(
    clips_path: str | Path = CLIPS,
    segments_path: str | Path = SEGMENTS,
    files: Iterable[str] | None = None,
    durations: dict[str, float] | None = None,
) -> dict[str, object]:
    """Read both sheets and report every problem.

    Give ``durations`` to also get the seconds of each clip that no segment
    covers.
    """
    clips, clip_read = read_rows(clips_path, CLIP_COLUMNS)
    segments, segment_read = read_rows(segments_path, SEGMENT_COLUMNS)
    problems = clip_read + segment_read + clip_problems(clips) + segment_problems(segments, clips)
    if files is not None:
        problems += [f"{name}: no row in the clip sheet" for name in gaps(clips, files)]
    out: dict[str, object] = {"summary": summary(clips, segments), "problems": problems}
    if durations is not None:
        missing = uncovered(segments, durations)
        out["uncovered"] = missing
        out["uncovered_s"] = round(sum(float(item["uncovered_s"]) for item in missing), 2)
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m groutx.labels")
    parser.add_argument("--clips", default=str(CLIPS), help="the clip label sheet")
    parser.add_argument("--segments", default=str(SEGMENTS), help="the segment label sheet")
    parser.add_argument("--files", nargs="*", help="clip files on disk that must have a row")
    parser.add_argument("--audacity", help="an Audacity label export to read into the segment sheet")
    parser.add_argument("--clip", help="the clip that the Audacity export belongs to")
    parser.add_argument("--write", action="store_true", help="write the exported rows into the sheet")
    parser.add_argument("--coverage", action="store_true", help="also report the seconds no segment covers")
    parser.add_argument("--audio", default=str(ROOT / "data" / "raw" / "roleplay"), help="the clips for --coverage")
    parser.add_argument("--progress", action="store_true", help="one line per clip: segments and outcome")
    parser.add_argument("--todo", action="store_true", help="with --progress, show only the clips not done")
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    durations = clip_durations(args.audio) if args.coverage else None

    if args.audacity:
        if not args.clip:
            parser.error("--audacity needs --clip, the file the labels belong to")
        known = {row["file"] for row in read_rows(args.clips, CLIP_COLUMNS)[0]}
        if Path(args.clip).name not in known:
            print(json.dumps({"problems": [f"{args.clip}: no row in the clip sheet"]}, indent=2))
            return 1
        imported = import_segments(args.audacity, args.clip, args.segments, write=args.write)
        imported["check"] = check(args.clips, args.segments, durations=durations)
        print(json.dumps(imported, ensure_ascii=False, indent=2))
        return 0 if not imported["problems"] and not imported["check"]["problems"] else 1

    report = check(args.clips, args.segments, args.files, durations=durations)
    if args.progress:
        clip_rows, _clip_read = read_rows(args.clips, CLIP_COLUMNS)
        segment_rows, _segment_read = read_rows(args.segments, SEGMENT_COLUMNS)
        every = progress(clip_rows, segment_rows)
        report["progress_summary"] = progress_summary(every)
        report["progress"] = [row for row in every if row["done"] == "no"] if args.todo else every
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if not report["problems"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
