"""Work unit 2.3: calibration. CCC and UAR per encoder layer count.

What this measures
- CCC (Lin's concordance correlation) for arousal and valence.
- UAR (unweighted average recall, macro recall) for state.
- One row per layer count. `pick_layers` takes the best mean of the three and
  the smallest layer count on a tie.

`d` has no ground-truth label in the emotion datasets, so no CCC is claimed
for it.

Data it needs (not in this repository)
- a labels CSV: ``path,t,arousal,valence,state``
- the audio files named by ``path``
- only speakers in ``data/splits/calibration.csv``

The datasets are not redistributed; see ``data/README.md``. Without the labels
this module stops with a clear message and does not guess a number.

    python -m groutx.calibrate --labels data/labels/calibration.csv --audio data/raw
"""

from __future__ import annotations

import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from .heads import RealRows

LAYER_GRID: tuple[int, ...] = (1, 2, 4, 8, 24)
CONSENT: str = "CONFIRMED"
LABEL_COLUMNS: tuple[str, ...] = ("path", "t", "arousal", "valence", "state", "speaker")
DEFAULT_SPLIT: str = "data/splits/calibration.csv"


def ccc(x: list[float] | np.ndarray, y: list[float] | np.ndarray) -> float:
    """Lin's concordance correlation coefficient, in [-1, 1].

    A flat line carries no information, so two constant series score 0.
    """
    a = np.asarray(x, dtype=float)
    b = np.asarray(y, dtype=float)
    if a.size == 0 or b.size == 0 or a.size != b.size:
        return 0.0
    mean_a, mean_b = float(a.mean()), float(b.mean())
    var_a = float(np.mean((a - mean_a) ** 2))
    var_b = float(np.mean((b - mean_b) ** 2))
    cov = float(np.mean((a - mean_a) * (b - mean_b)))
    denom = var_a + var_b + (mean_a - mean_b) ** 2
    if denom <= 1e-15:
        return 0.0
    return 2.0 * cov / denom


def uar(y_true: list[int] | np.ndarray, y_pred: list[int] | np.ndarray) -> float:
    """Unweighted average recall: mean recall over the classes that occur.

    Only classes present in `y_true` count, so a class that never appears does
    not pull the number down.
    """
    truth = np.asarray(y_true, dtype=int)
    pred = np.asarray(y_pred, dtype=int)
    if truth.size == 0 or truth.size != pred.size:
        return 0.0
    recalls: list[float] = []
    for label in np.unique(truth):
        mask = truth == label
        recalls.append(float(np.mean(pred[mask] == label)))
    return float(np.mean(recalls))


def _score(row: dict[str, float]) -> float:
    return float(np.mean([row["ccc_arousal"], row["ccc_valence"], row["uar"]]))


def pick_layers(table: list[dict[str, float]]) -> int:
    """Best mean CCC/UAR; the smallest layer count wins a tie."""
    if not table:
        raise ValueError("no calibration rows to pick from")
    best = max(table, key=lambda row: (_score(row), -row["layers"]))
    return int(best["layers"])


class MissingAudio(FileNotFoundError):
    """One or more labelled audio files are absent."""

    def __init__(self, names: list[str]) -> None:
        self.names = list(names)
        super().__init__(", ".join(self.names))

    def __str__(self) -> str:
        return f"missing audio: {', '.join(self.names)}"


def missing_audio(
    labels: dict[str, list[dict[str, float]]], audio_root: str | Path
) -> list[str]:
    """Every labelled file that is not under `audio_root`, sorted by name."""
    root = Path(audio_root)
    return sorted(name for name in labels if not (root / name).exists())


def _allowed_speakers(split_path: str | Path) -> set[str]:
    with open(split_path, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        names = tuple(reader.fieldnames or ())
        # The split files name the column speaker_id; older ones say speaker.
        column = "speaker_id" if "speaker_id" in names else "speaker"
        if column not in names:
            raise ValueError(f"{split_path}: needs a speaker column")
        return {row[column].strip() for row in reader if row.get(column)}


def check_labels(
    labels_path: str | Path,
    split_path: str | Path = DEFAULT_SPLIT,
    audio_root: str | Path = "data/raw",
) -> list[str]:
    """Check a label file before any scoring. Returns every problem found.

    Rejects unknown or missing columns, speakers that are not in the
    calibration split, and audio files that do not exist. An empty list means
    the file is ready to calibrate.
    """
    problems: list[str] = []
    try:
        with open(labels_path, newline="", encoding="utf-8") as handle:
            columns = csv.DictReader(handle).fieldnames or []
    except FileNotFoundError:
        return [f"labels file missing: {labels_path}"]

    unknown = sorted(set(columns) - set(LABEL_COLUMNS))
    missing = sorted(set(LABEL_COLUMNS) - set(columns))
    if unknown:
        problems.append("unknown columns: " + ", ".join(unknown))
    if missing:
        problems.append("missing columns: " + ", ".join(missing))
    if problems:
        return problems

    try:
        allowed = _allowed_speakers(split_path)
    except FileNotFoundError:
        return problems + [f"split file missing: {split_path}"]
    except ValueError as exc:
        return problems + [f"split file problem: {exc}"]

    stranger_speakers: set[str] = set()
    n_rows = 0
    with open(labels_path, newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            n_rows += 1
            speaker = (row.get("speaker") or "").strip()
            if speaker not in allowed:
                stranger_speakers.add(speaker)
    if n_rows == 0:
        problems.append("no label rows")
    if stranger_speakers:
        problems.append(
            "speakers not in calibration.csv: " + ", ".join(sorted(stranger_speakers))
        )

    try:
        grouped = read_labels(labels_path)
    except ValueError as exc:
        problems.append(str(exc))
        return problems
    absent = missing_audio(grouped, audio_root)
    if absent:
        problems.append("missing audio files: " + ", ".join(absent))
    return problems


def read_labels(path: str | Path) -> dict[str, list[dict[str, float]]]:
    """Group labels by file path. Raises FileNotFoundError when absent."""
    grouped: dict[str, list[dict[str, float]]] = defaultdict(list)
    with open(path, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or set(reader.fieldnames) != set(LABEL_COLUMNS):
            raise ValueError(
                f"{path}: columns must be exactly {', '.join(LABEL_COLUMNS)}"
            )
        for raw in reader:
            grouped[raw["path"]].append(
                {
                    "t": float(raw["t"]),
                    "arousal": float(raw["arousal"]),
                    "valence": float(raw["valence"]),
                    "state": int(raw["state"]),
                }
            )
    return dict(grouped)


def evaluate_clip(
    layers: int, audio_path: str | Path, labels: list[dict[str, float]], seed: int = 22
) -> tuple[list[float], list[float], list[float], list[int], list[int]]:
    """One clip: return (true_a, pred_a, true_v, pred_v, true_s, pred_s) parts."""
    source = RealRows(consent_response=CONSENT, layers=layers, seed=seed)
    table = {int(round(row.t)): row for row in source.rows_from_file(str(audio_path))}
    true_a, pred_a, true_v, pred_v, true_s, pred_s = [], [], [], [], [], []
    for item in labels:
        row = table.get(int(round(item["t"])))
        if row is None:
            continue
        true_a.append(item["arousal"])
        pred_a.append(row.arousal)
        true_v.append(item["valence"])
        pred_v.append(row.valence)
        true_s.append(item["state"])
        pred_s.append(row.state)
    return true_a, pred_a, true_v, pred_v, true_s, pred_s


def calibrate(
    labels: dict[str, list[dict[str, float]]],
    audio_root: str | Path,
    layer_grid: tuple[int, ...] = LAYER_GRID,
    seed: int = 22,
) -> list[dict[str, float]]:
    """One metrics row per layer count, over every labelled clip."""
    root = Path(audio_root)
    missing = missing_audio(labels, root)
    if missing:
        raise MissingAudio(missing)
    table: list[dict[str, float]] = []
    for layers in layer_grid:
        all_true_a, all_pred_a = [], []
        all_true_v, all_pred_v = [], []
        all_true_s, all_pred_s = [], []
        for name, items in labels.items():
            path = root / name
            ta, pa, tv, pv, ts, ps = evaluate_clip(layers, path, items, seed=seed)
            all_true_a += ta
            all_pred_a += pa
            all_true_v += tv
            all_pred_v += pv
            all_true_s += ts
            all_pred_s += ps
        if not all_true_a:
            continue
        table.append(
            {
                "layers": float(layers),
                "ccc_arousal": ccc(all_true_a, all_pred_a),
                "ccc_valence": ccc(all_true_v, all_pred_v),
                "uar": uar(all_true_s, all_pred_s),
            }
        )
    return table


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if "-h" in args or "--help" in args:
        print(
            "usage: python -m groutx.calibrate --labels CSV "
            "[--split CSV] [--audio DIR] [--json OUT]",
            file=sys.stderr,
        )
        return 2

    def take(flag: str, default: str) -> str:
        if flag in args:
            at = args.index(flag)
            if at + 1 >= len(args):
                raise SystemExit(f"{flag} needs a value")
            return args[at + 1]
        return default

    labels_path = take("--labels", "data/labels/calibration.csv")
    audio_root = take("--audio", "data/raw")
    json_out = take("--json", "")
    split_path = take("--split", DEFAULT_SPLIT)

    problems = check_labels(labels_path, split_path, audio_root)
    if problems:
        print("label file rejected:", file=sys.stderr)
        for problem in problems:
            print(f"  {problem}", file=sys.stderr)
        return 2

    try:
        labels = read_labels(labels_path)
    except FileNotFoundError:
        print(
            f"calibration labels missing: {labels_path}\n"
            "The datasets are not redistributed. Download them per data/README.md, "
            "label the calibration speakers, then run this command again.",
            file=sys.stderr,
        )
        return 2
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2

    try:
        table = calibrate(labels, audio_root)
    except MissingAudio as exc:
        print("missing audio files:", file=sys.stderr)
        for name in exc.names:
            print(f"  {name}", file=sys.stderr)
        print("Calibration stopped. No layer count was picked.", file=sys.stderr)
        return 2
    if not table:
        print(
            f"no labelled audio found under {audio_root}; nothing to calibrate",
            file=sys.stderr,
        )
        return 2

    for row in table:
        print(
            f"layers={int(row['layers']):2d}  "
            f"ccc_arousal={row['ccc_arousal']:.3f}  "
            f"ccc_valence={row['ccc_valence']:.3f}  "
            f"uar={row['uar']:.3f}  "
            f"mean={_score(row):.3f}"
        )
    chosen = pick_layers(table)
    print(f"shipped layers: {chosen}")

    if json_out:
        Path(json_out).write_text(
            json.dumps({"table": table, "shipped_layers": chosen}, indent=2),
            encoding="utf-8",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
