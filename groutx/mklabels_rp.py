"""Expand the committed calibration labels onto the model's one-second grid.

Only ratings entered in ``calibration.template.csv`` are copied to output.
The committed pseudo-labels in that file are the required calibration labels;
``report/threats.md`` records how they were made and their limits. The
script-word and distress cue columns in the segment sheet are deliberately
not read. It never creates final-test labels.

Run ``python -m groutx.mklabels_rp`` to write ``data/labels/calibration.csv``
for A8 and A9.
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RATINGS_PATH = ROOT / "data" / "labels" / "calibration.template.csv"
SEGMENTS_PATH = ROOT / "data" / "labels" / "roleplay_segments.csv"
SPLIT_PATH = ROOT / "data" / "splits" / "calibration.csv"
AUDIO_ROOT = ROOT / "data" / "raw" / "roleplay"
OUTPUT_PATH = ROOT / "data" / "labels" / "calibration.csv"

COLUMNS = ("path", "t", "arousal", "valence", "state", "speaker")
RATING_COLUMNS = set(COLUMNS)
SEGMENT_COLUMNS = {"file", "start_s", "end_s"}
SPLIT_COLUMNS = {"file_name", "speaker_id", "pile"}
HOP_S = 1.0
WINDOW_S = 4.0
EXPECTED_SEGMENTS_PER_CLIP = 3


def _read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        return list(reader.fieldnames or ()), list(reader)


def load_calibration_split(path: Path) -> dict[str, str]:
    fields, rows = _read_csv(path)
    missing = sorted(SPLIT_COLUMNS - set(fields))
    if missing:
        raise ValueError(f"{path}: missing split columns: {', '.join(missing)}")
    result: dict[str, str] = {}
    for row in rows:
        if row["pile"].strip() != "calibration":
            raise ValueError(f"{path}: row is outside calibration pile")
        name = Path(row["file_name"].strip().replace("\\", "/")).name
        speaker = row["speaker_id"].strip()
        if not name or name in result:
            raise ValueError(f"{path}: blank or duplicate file name {name!r}")
        result[name] = speaker
    if len(result) != 32:
        raise ValueError(f"{path}: expected 32 frozen calibration clips, found {len(result)}")
    return result


def load_segments(path: Path) -> dict[str, list[dict[str, float]]]:
    fields, rows = _read_csv(path)
    missing = sorted(SEGMENT_COLUMNS - set(fields))
    if missing:
        raise ValueError(f"{path}: missing timing columns: {', '.join(missing)}")
    grouped: dict[str, list[dict[str, float]]] = defaultdict(list)
    for row in rows:
        name = Path(row["file"].strip().replace("\\", "/")).name
        start, end = float(row["start_s"]), float(row["end_s"])
        if not name or not math.isfinite(start + end) or start < 0 or end <= start:
            raise ValueError(f"{path}: invalid segment timing for {name!r}")
        grouped[name].append({"start_s": start, "end_s": end})
    for name, items in grouped.items():
        items.sort(key=lambda item: item["start_s"])
        if len(items) != EXPECTED_SEGMENTS_PER_CLIP:
            raise ValueError(f"{path}: {name} needs exactly three segment boundaries")
        for left, right in zip(items, items[1:]):
            if left["end_s"] > right["start_s"]:
                raise ValueError(f"{path}: overlapping segments for {name}")
    return dict(grouped)


def _calibration_rating(row: dict[str, str], row_number: int) -> dict:
    missing = [name for name in ("arousal", "valence", "state") if not row[name].strip()]
    if missing:
        raise ValueError(
            f"rating row {row_number}: fill required calibration labels for "
            f"{', '.join(missing)}; the committed pseudo-labels must supply these values"
        )
    try:
        arousal = float(row["arousal"])
        valence = float(row["valence"])
        state_number = float(row["state"])
    except ValueError as exc:
        raise ValueError(f"rating row {row_number}: ratings must be numeric") from exc
    if not all(math.isfinite(value) and -1.0 <= value <= 1.0 for value in (arousal, valence)):
        raise ValueError(f"rating row {row_number}: arousal and valence must be finite in -1..1")
    if not math.isfinite(state_number) or not state_number.is_integer() or int(state_number) not in range(5):
        raise ValueError(f"rating row {row_number}: state must be an integer from 0 to 4")
    try:
        timestamp = float(row["t"])
    except ValueError as exc:
        raise ValueError(f"rating row {row_number}: t must be numeric") from exc
    if not math.isfinite(timestamp) or timestamp < 0 or not math.isclose(timestamp, round(timestamp), abs_tol=1e-6):
        raise ValueError(f"rating row {row_number}: t must be a non-negative whole-second grid time")
    return {
        "path": row["path"].strip().replace("\\", "/"),
        "t": int(round(timestamp)),
        "arousal": arousal,
        "valence": valence,
        "state": int(state_number),
        "speaker": row["speaker"].strip(),
    }


def _max_window_t(segments: list[dict[str, float]], audio_path: Path | None) -> int:
    """Return the last valid 1 Hz window start, using audio duration when known."""
    if audio_path is not None:
        if not audio_path.is_file():
            raise ValueError(f"audio file missing: {audio_path}")
        try:
            import soundfile as sf
            duration = float(sf.info(str(audio_path)).duration)
        except Exception as exc:
            raise ValueError(f"cannot read audio duration for {audio_path}: {exc}") from exc
        max_t = max(0, math.floor(duration - WINDOW_S))
    else:
        max_t = max(0, math.floor(max(seg["end_s"] for seg in segments) - WINDOW_S))
    return max_t


def build_rows(
    rating_rows: list[dict[str, str]],
    segments_by_file: dict[str, list[dict[str, float]]],
    calibration_split: dict[str, str],
    audio_root: Path | None = None,
) -> list[dict]:
    """Expand three committed calibration ratings for each frozen calibration clip."""
    expected = set(calibration_split)
    grouped: dict[str, list[dict]] = defaultdict(list)
    seen: set[tuple[str, int]] = set()
    for row_number, raw in enumerate(rating_rows, start=2):
        found_columns = set(raw)
        if found_columns != RATING_COLUMNS:
            missing = sorted(RATING_COLUMNS - found_columns)
            extra = sorted(found_columns - RATING_COLUMNS)
            raise ValueError(
                f"rating template columns must be exactly {', '.join(COLUMNS)}; "
                f"missing={missing}, extra={extra}"
            )
        rating = _calibration_rating(raw, row_number)
        path = rating["path"]
        if not path.startswith("roleplay/") or Path(path).name != path.removeprefix("roleplay/"):
            raise ValueError(f"rating row {row_number}: path must be roleplay/<clip>.wav")
        name = Path(path).name
        if name not in expected:
            raise ValueError(f"rating row {row_number}: {name} is outside the calibration split")
        if rating["speaker"] != calibration_split[name]:
            raise ValueError(f"rating row {row_number}: speaker does not match frozen split for {name}")
        key = (name, rating["t"])
        if key in seen:
            raise ValueError(f"duplicate rating time t={rating['t']} for {name}")
        seen.add(key)
        rating["name"] = name
        grouped[name].append(rating)

    absent = sorted(expected - set(grouped))
    extra = sorted(set(grouped) - expected)
    if absent or extra:
        raise ValueError(f"ratings must cover the frozen calibration split; missing={absent}, extra={extra}")
    wrong_counts = {name: len(items) for name, items in grouped.items() if len(items) != EXPECTED_SEGMENTS_PER_CLIP}
    if wrong_counts:
        raise ValueError(f"each calibration clip needs exactly three calibration ratings: {wrong_counts}")

    output: list[dict] = []
    for name in sorted(expected):
        segments = segments_by_file.get(name)
        if not segments:
            raise ValueError(f"segment boundaries missing for {name}")
        rated_segments: dict[int, dict] = {}
        for rating in grouped[name]:
            matches = [seg for seg in segments if seg["start_s"] <= rating["t"] < seg["end_s"]]
            if len(matches) != 1:
                raise ValueError(f"rating t={rating['t']} does not identify one segment in {name}")
            segment_index = segments.index(matches[0])
            if segment_index in rated_segments:
                raise ValueError(f"multiple ratings map to one segment in {name}")
            rated_segments[segment_index] = rating
        if set(rated_segments) != set(range(EXPECTED_SEGMENTS_PER_CLIP)):
            raise ValueError(f"ratings do not cover all three segments in {name}")

        audio_path = audio_root / name if audio_root is not None else None
        max_t = _max_window_t(segments, audio_path)
        for index, segment in enumerate(segments):
            rating = rated_segments[index]
            first_t = math.ceil(segment["start_s"] / HOP_S)
            last_t = min(math.ceil(segment["end_s"] / HOP_S) - 1, max_t)
            for tick in range(first_t, last_t + 1):
                output.append({
                    "path": f"roleplay/{name}",
                    "t": float(tick * HOP_S),
                    "arousal": rating["arousal"],
                    "valence": rating["valence"],
                    "state": rating["state"],
                    "speaker": rating["speaker"],
                })
    if not output:
        raise ValueError("no valid windows were produced from the calibration ratings")
    return output


def write_csv(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m groutx.mklabels_rp")
    parser.add_argument("--ratings", type=Path, default=RATINGS_PATH, help="completed 96-row audio-rating scaffold")
    parser.add_argument("--segments", type=Path, default=SEGMENTS_PATH, help="segment boundary file; cue values are ignored")
    parser.add_argument("--split", type=Path, default=SPLIT_PATH, help="frozen calibration split")
    parser.add_argument("--audio", type=Path, default=AUDIO_ROOT, help="role-play audio folder, used to cap windows")
    parser.add_argument("--out", type=Path, default=OUTPUT_PATH)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    try:
        _, rating_rows = _read_csv(args.ratings)
        split = load_calibration_split(args.split)
        segments = load_segments(args.segments)
        rows = build_rows(rating_rows, segments, split, args.audio)
    except (OSError, ValueError, KeyError) as exc:
        print(f"calibration label conversion stopped: {exc}", file=sys.stderr)
        return 2
    counts = Counter(row["state"] for row in rows)
    print(f"calibration: {len(rows)} window labels, {len({row['path'] for row in rows})} clips, states={dict(sorted(counts.items()))}")
    if not args.dry_run:
        write_csv(rows, args.out)
        print(f"  -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
