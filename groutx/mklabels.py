"""A6/A7 helper: derive weak window labels from RAVDESS and TESS emotion tags.

Reads data/splits/train.csv (4,240 clips) and data/manifest.csv (paths +
emotions), joins on file name, and writes data/labels/train_windows.csv with
the columns train.py expects:

    path, t, arousal, valence, state, speaker

Each acted clip is ≤5 s and gets one window at t=0 with weak labels derived
from the Russell circumplex: angry and disgust → state 0 (PROTECTED-class);
fearful/surprise → state 2 (SLOW DOWN-class); etc. These are proxies, not
human annotations.

    python -m groutx.mklabels              # write data/labels/train_windows.csv
    python -m groutx.mklabels --dry-run    # print the first 10 rows
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

ROOT: Path = Path(__file__).resolve().parent.parent

TRAIN_SPLIT: Path = ROOT / "data" / "splits" / "train.csv"
MANIFEST: Path = ROOT / "data" / "manifest.csv"
OUT_PATH: Path = ROOT / "data" / "labels" / "train_windows.csv"

COLUMNS = ("path", "t", "arousal", "valence", "state", "speaker")

# Russell circumplex weak labels per emotion category.
# state: 0=distressed (PROTECTED), 1=declining, 2=slow-down, 3=settled, 4=neutral
_LABELS: dict[str, tuple[float, float, int]] = {
    # arousal, valence, state
    "neutral": (0.0, 0.0, 4),
    "calm": (-0.3, 0.4, 3),
    "happy": (0.5, 0.7, 3),
    "sad": (-0.5, -0.6, 1),
    "angry": (0.7, -0.7, 0),
    "fearful": (0.6, -0.5, 2),
    "fear": (0.6, -0.5, 2),
    "disgust": (0.4, -0.7, 0),
    "surprised": (0.6, 0.2, 2),
    "surprise": (0.6, 0.2, 2),
    "ps": (0.6, 0.5, 2),  # TESS pleasant surprise
}


def emotion_labels(emotion: str) -> tuple[float, float, int] | None:
    return _LABELS.get(emotion.strip().lower())


def build_rows(
    train_path: str | Path = TRAIN_SPLIT,
    manifest_path: str | Path = MANIFEST,
) -> list[dict]:
    # file_name → speaker_id from train split
    split: dict[str, str] = {}
    with open(train_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            name = row.get("file_name", "").strip()
            if name:
                split[name.casefold()] = (row.get("speaker_id") or "").strip()

    # file_name → (path, emotion) from manifest
    path_emotion: dict[str, tuple[str, str]] = {}
    with open(manifest_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            p = row.get("path", "").strip()
            e = row.get("emotion", "").strip()
            if p and e:
                name = Path(p).name.casefold()
                if name not in path_emotion:
                    path_emotion[name] = (p, e)

    rows = []
    missing_audio = []
    unknown_emotion = []

    for name_lower, speaker in split.items():
        entry = path_emotion.get(name_lower)
        if entry is None:
            missing_audio.append(name_lower)
            continue
        rel_path, emotion = entry
        labels = emotion_labels(emotion)
        if labels is None:
            unknown_emotion.append(emotion)
            continue
        arousal, valence, state = labels
        rows.append(
            {
                "path": rel_path,
                "t": 0,
                "arousal": arousal,
                "valence": valence,
                "state": state,
                "speaker": speaker,
            }
        )

    if missing_audio:
        print(
            f"[mklabels] {len(missing_audio)} train clips not found in manifest",
            file=sys.stderr,
        )
    if unknown_emotion:
        seen = sorted(set(unknown_emotion))
        print(
            f"[mklabels] {len(unknown_emotion)} rows with unknown emotion: {seen}",
            file=sys.stderr,
        )
    return rows


def write_labels(
    rows: list[dict],
    out_path: str | Path = OUT_PATH,
) -> Path:
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(COLUMNS))
        writer.writeheader()
        writer.writerows(rows)
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m groutx.mklabels")
    parser.add_argument("--dry-run", action="store_true",
                        help="print first 10 rows, do not write")
    parser.add_argument("--train", default=str(TRAIN_SPLIT))
    parser.add_argument("--manifest", default=str(MANIFEST))
    parser.add_argument("--out", default=str(OUT_PATH))
    args = parser.parse_args(argv if argv is not None else sys.argv[1:])

    rows = build_rows(args.train, args.manifest)
    print(f"rows: {len(rows)}")

    if args.dry_run:
        for r in rows[:10]:
            print(r)
        return 0

    out = write_labels(rows, args.out)
    print(f"written: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
