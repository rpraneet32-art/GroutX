"""Proposals for C4: three stretches per clip, so a person only types the words.

    python -m groutx.propose                        # every clip in data/raw/roleplay
    python -m groutx.propose --clip rp_s01_en_calm_1.wav
    python -m groutx.propose --clip rp_s01_en_calm_1.wav --out mine.csv

The tool reads a clip, finds the speech, and cuts it at its pauses into three
stretches. It writes the times to ``data/labels/roleplay_segments_auto.csv``
and one Audacity label file per clip in ``data/labels/audacity_auto/``, with
the name ``?``.

The worker then opens the clip in Audacity, imports that label track
(File > Import > Labels), replaces each ``?`` with the state from the guide,
and uses File > Export > Export Labels. The export goes into the real sheet
with ``python -m groutx.labels --audacity ... --write``.

The real sheets are never touched here. A time here is a guess, and ``?`` is
never a state: the checker refuses it.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

from groutx import audio, asr, labels

ROOT: Path = Path(__file__).resolve().parent.parent
CLIP_DIR: Path = ROOT / "data" / "raw" / "roleplay"
AUTO: Path = ROOT / "data" / "labels" / "roleplay_segments_auto.csv"
AUTO_LABELS: Path = ROOT / "data" / "labels" / "audacity_auto"
SECOND_SHEET: Path = ROOT / "data" / "labels" / "roleplay_segments_b.csv"
AUTO_COLUMNS: tuple[str, ...] = ("file", "start_s", "end_s", "text")
FORBIDDEN: tuple[Path, ...] = (labels.CLIPS, labels.SEGMENTS, SECOND_SHEET)

STRETCHES: int = 3  # the guide asks for three marked stretches
MIN_PAUSE_S: float = 0.12  # a shorter quiet run is not a pause between phrases
MIN_SEGMENT_S: float = 1.0  # no stretch shorter than this
MAX_SLIDE_S: float = 4.0  # a pause further than this from the target is ignored
PLACEHOLDER: str = "?"  # a state that no checker accepts, so it must be typed


# --- where the speech is --------------------------------------------------


def speech_span(x: np.ndarray, sr: int) -> tuple[float, float] | None:
    """First and last second that hold speech, or None if the clip is silent."""
    marks = audio.voiced_marks(x)
    frames = np.flatnonzero(marks)
    if frames.size == 0:
        return None
    hop = audio.FRAME_HOP_S
    start = float(frames[0]) * hop
    end = min(len(x) / sr, (float(frames[-1]) + 1.0) * hop + audio.FRAME_S)
    return start, end


def pauses(x: np.ndarray) -> list[float]:
    """The middle second of every quiet run inside the speech, longest first.

    A run at the very start or the very end is not a pause between two
    stretches, so only runs with speech on both sides count.
    """
    marks = audio.voiced_marks(x)
    frames = np.flatnonzero(marks)
    if frames.size == 0:
        return []
    hop = audio.FRAME_HOP_S
    runs: list[tuple[float, float]] = []
    run_start: int | None = None
    for i in range(int(frames[0]), int(frames[-1]) + 1):
        if not marks[i]:
            if run_start is None:
                run_start = i
            continue
        if run_start is not None:
            run_s = (i - run_start) * hop
            if run_s >= MIN_PAUSE_S:
                runs.append(((run_start + i) / 2.0 * hop, run_s))
            run_start = None
    return [mid for mid, _run in sorted(runs, key=lambda item: -item[1])]


def edges(x: np.ndarray, sr: int) -> list[float] | None:
    """The start, the two cuts and the end of one clip, in seconds."""
    span = speech_span(x, sr)
    if span is None:
        return None
    start, end = span
    found = pauses(x)
    cuts: list[float] = []
    for k in range(1, STRETCHES):
        target = start + (end - start) * k / STRETCHES
        choice: float | None = None
        for mid in sorted(found, key=lambda value: abs(value - target)):
            if abs(mid - target) > MAX_SLIDE_S:
                break
            if mid <= start + MIN_SEGMENT_S or mid >= end - MIN_SEGMENT_S:
                continue
            if cuts and mid <= cuts[-1] + MIN_SEGMENT_S:
                continue
            choice = mid
            break
        cuts.append(target if choice is None else choice)
    return [start, *cuts, end]


def load(path: str | Path) -> tuple[np.ndarray, int]:
    """Read a clip at the rate the voice tools use.

    ``voiced_marks`` counts frames of ``audio.FRAME_HOP_SAMPLES`` samples, so it
    only reads 8 kHz audio. The role-play clips are 16 kHz, and a frame of one
    at 16 kHz is 5 ms, not 10 ms: times read from it would be twice too long.
    """
    x, sr = audio.read_mono(str(path))
    return audio.resample(x, sr, audio.SAMPLE_RATE), audio.SAMPLE_RATE


def stretches(path: str | Path) -> list[tuple[float, float]]:
    """Three stretches of one clip, with the pauses as the cuts when there are."""
    x, sr = load(path)
    found = edges(x, sr)
    if found is None:
        return []
    out = []
    for begin, finish in zip(found, found[1:]):
        if finish - begin > 0.01:
            out.append((round(begin, 3), round(finish, 3)))
    return out


def transcript_words(segments, spans: list[tuple[float, float]]) -> list[str]:
    """The words Whisper heard, put in the stretch that holds them.

    Whisper returns its own segments, each with a start and an end. A segment
    belongs to the stretch that holds its middle, so a word near a cut does not
    land in the wrong row. One pass per clip is also much faster than one pass
    per stretch.
    """
    buckets: list[list[str]] = [[] for _ in spans]
    for segment in segments:
        middle = (float(segment.start) + float(segment.end)) / 2.0
        for i, (begin, finish) in enumerate(spans):
            if begin <= middle < finish:
                buckets[i].append(str(segment.text).strip())
                break
    return [" ".join(part for part in bucket if part).strip() for bucket in buckets]


def listen(path: str | Path, spans: list[tuple[float, float]], model) -> list[str]:
    """The words of each stretch of one clip, from the speech-to-text model."""
    samples = asr.load_audio(path)  # 16 kHz, what Whisper reads
    found, _info = model.transcribe(samples, vad_filter=False)
    return transcript_words(found, spans)


# --- the files ------------------------------------------------------------


def write(dest: str | Path, rows: list[dict[str, str]]) -> Path:
    """Write the proposal sheet. The real sheets are refused, not overwritten."""
    dest = Path(dest)
    if dest.resolve() in {path.resolve() for path in FORBIDDEN}:
        raise ValueError(f"{dest}: this is a real label sheet, so the tool will not write it")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with open(dest, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(AUTO_COLUMNS))
        writer.writeheader()
        writer.writerows(rows)
    return dest


def write_labels(rows: list[dict[str, str]], folder: str | Path) -> list[Path]:
    """One Audacity label file per clip, so the worker imports it and types the words."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    out: list[Path] = []
    written: dict[str, list[str]] = {}
    for row in rows:
        written.setdefault(row["file"], []).append(
            f"{float(row['start_s']):.6f}\t{float(row['end_s']):.6f}\t{PLACEHOLDER}"
        )
    for name, lines in written.items():
        path = folder / (Path(name).stem + ".txt")
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        out.append(path)
    return out


def propose(
    folder: str | Path = CLIP_DIR,
    out: str | Path = AUTO,
    labels_dir: str | Path | None = AUTO_LABELS,
    names: list[str] | None = None,
    transcript: bool = False,
    model=None,
) -> dict[str, object]:
    """Make the proposal rows for every clip, or for the names given.

    ``transcript`` adds the words that the speech-to-text model hears in each
    stretch. It is off by default: it is slow on a CPU, and a run over all 62
    clips takes a while. A word here still is not a label.
    """
    if names:
        paths = [Path(name) if Path(name).exists() else Path(folder) / Path(name).name for name in names]
    else:
        paths = sorted(Path(folder).glob("*.wav"))
    if transcript and model is None:
        model = asr.load_model(offline=True)  # the weights are in models/whisper
    rows: list[dict[str, str]] = []
    silent: list[str] = []
    clips = 0
    for path in paths:
        found = stretches(path)
        if not found:
            silent.append(path.name)
            continue
        clips += 1
        words = listen(path, found, model) if transcript else [""] * len(found)
        rows += [
            {
                "file": path.name,
                "start_s": f"{begin:.3f}",
                "end_s": f"{finish:.3f}",
                "text": " ".join(text.split()),  # one line per row
            }
            for (begin, finish), text in zip(found, words)
        ]
    written = write(out, rows)
    report: dict[str, object] = {
        "clips": clips,
        "rows": len(rows),
        "out": str(written),
        "no_speech": silent,
        "transcript": bool(transcript),
    }
    if labels_dir is not None:
        report["labels"] = len(write_labels(rows, labels_dir))
    return report


# --- the command line -----------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="propose three stretches per clip")
    parser.add_argument("--clip", action="append", help="one clip name; repeat for more")
    parser.add_argument("--dir", default=str(CLIP_DIR), help="the folder of clips")
    parser.add_argument("--out", default=str(AUTO), help="the proposal sheet to write")
    parser.add_argument("--labels-dir", default=str(AUTO_LABELS), help="the Audacity label folder")
    parser.add_argument("--no-labels", action="store_true", help="write the sheet only")
    parser.add_argument("--transcript", action="store_true", help="also write the words Whisper hears")
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    report = propose(
        args.dir,
        args.out,
        None if args.no_labels else args.labels_dir,
        args.clip,
        transcript=args.transcript,
    )
    print(json.dumps(report, indent=2))
    return 0 if report["rows"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
