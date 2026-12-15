"""Work unit A9: isotonic calibration of the raw distress score.

The raw ``d`` score is the fixed seeded projection in ``groutx/heads.py``.
Isotonic regression maps that score to a calibrated probability of distress.
It can re-scale the score, but it cannot change its ranking.

Target and fit rule
-------------------
- Raw score: the uncalibrated ``d`` from ``RealRows`` (before any calibrator).
- Target: 1 when the human calibration rating is ``state == 0``
  (distressed), else 0.
- Fit data: calibration split only (``data/labels/calibration.csv``).
  Final-test labels are never read here.

Run after the 96 audio ratings are filled:

    python -m groutx.isotonic
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.isotonic import IsotonicRegression

from .calibrate import check_labels, read_labels

ROOT: Path = Path(__file__).resolve().parent.parent
D_CALIBRATOR_PATH: Path = ROOT / "models" / "d_calibrator.joblib"
DEFAULT_LABELS: Path = ROOT / "data" / "labels" / "calibration.csv"
DEFAULT_SPLIT: Path = ROOT / "data" / "splits" / "calibration.csv"
DEFAULT_AUDIO_ROOT: Path = ROOT / "data" / "raw"
DEFAULT_HEADS: Path = ROOT / "models" / "heads.joblib"
DEFAULT_TRAIN_SPLIT: Path = ROOT / "data" / "splits" / "train.csv"
TARGET_NAME: str = "state==0"


class DCalibrator:
    """Isotonic map from raw ``d`` (0..1) to a calibrated distress probability."""

    def __init__(self, iso: IsotonicRegression, n_fit: int,
                 target: str = TARGET_NAME) -> None:
        self.iso = iso
        self.n_fit = int(n_fit)
        self.target = target

    def predict(self, raw_d) -> np.ndarray:
        """Return calibrated probabilities in 0..1 for raw scores in 0..1."""
        values = np.asarray(raw_d, dtype=float)
        if values.size == 0:
            return np.zeros(0, dtype=float)
        if not np.isfinite(values).all():
            raise ValueError("raw d scores must be finite")
        if values.min() < 0.0 or values.max() > 1.0:
            raise ValueError("raw d scores must be in 0..1")
        out = self.iso.predict(np.clip(values, 0.0, 1.0))
        return np.clip(np.asarray(out, dtype=float), 0.0, 1.0)

    def save(self, path: str | Path = D_CALIBRATOR_PATH) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {"iso": self.iso, "n_fit": self.n_fit, "target": self.target},
            target,
        )
        return target

    @classmethod
    def load(cls, path: str | Path = D_CALIBRATOR_PATH) -> "DCalibrator":
        target = Path(path)
        if not target.is_file():
            raise FileNotFoundError(f"no distress calibrator at {target}")
        got = joblib.load(target)
        return cls(
            iso=got["iso"],
            n_fit=int(got.get("n_fit", 0)),
            target=got.get("target", TARGET_NAME),
        )


def fit(raw_d, targets, *, target: str = TARGET_NAME) -> DCalibrator:
    """Fit an isotonic map on raw d scores and binary 0/1 distress targets."""
    raw = np.asarray(raw_d, dtype=float)
    y = np.asarray(targets, dtype=float)
    if raw.ndim != 1 or y.ndim != 1 or raw.size != y.size:
        raise ValueError("raw d and targets must be 1-D arrays of the same length")
    if raw.size < 2:
        raise ValueError("calibration needs at least 2 rows")
    if not np.isfinite(raw).all():
        raise ValueError("raw d scores must be finite")
    if raw.min() < 0.0 or raw.max() > 1.0:
        raise ValueError("raw d scores must be in 0..1")
    if not np.isfinite(y).all() or not set(np.unique(y)) <= {0.0, 1.0}:
        raise ValueError("targets must be 0/1")
    if np.unique(y).size < 2:
        raise ValueError("calibration needs both classes (0 and 1)")
    iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
    iso.fit(raw, y)
    return DCalibrator(iso=iso, n_fit=raw.size, target=target)


def reliability(y_true, y_prob, bins: int = 10) -> list[dict[str, float | int]]:
    """Return per-bin predicted vs observed distress rates."""
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(y_prob, dtype=float)
    if y.size != p.size:
        raise ValueError("y_true and y_prob must have the same length")
    if bins < 1:
        raise ValueError("bins must be at least 1")
    edges = np.linspace(0.0, 1.0, bins + 1)
    rows: list[dict[str, float | int]] = []
    for index in range(bins):
        lo, hi = float(edges[index]), float(edges[index + 1])
        if index == bins - 1:
            mask = (p >= lo) & (p <= hi)
        else:
            mask = (p >= lo) & (p < hi)
        count = int(mask.sum())
        rows.append({
            "lo": lo,
            "hi": hi,
            "count": count,
            "mean_pred": round(float(p[mask].mean()), 4) if count else None,
            "observed": round(float(y[mask].mean()), 4) if count else None,
        })
    return rows


def raw_scores_for_labels(labels_path: str | Path, audio_root: str | Path,
                          layers: int, seed: int = 22
                          ) -> tuple[np.ndarray, np.ndarray]:
    """Compute raw d scores and state==0 targets for calibration labels."""
    from .heads import RealRows

    grouped = read_labels(labels_path)
    root = Path(audio_root)
    source = RealRows(consent_response="CONFIRMED", layers=layers, seed=seed,
                      calibrator_path=None)
    raw: list[float] = []
    targets: list[float] = []
    for name in sorted(grouped):
        rows = {int(round(row.t)): row for row in source.rows_from_file(str(root / name))}
        for item in sorted(grouped[name], key=lambda value: value["t"]):
            index = int(round(item["t"]))
            if index not in rows:
                raise ValueError(f"no model window for {name} at t={item['t']}")
            raw.append(float(rows[index].d))
            targets.append(1.0 if int(item["state"]) == 0 else 0.0)
    if not raw:
        raise ValueError("no calibration labels matched a model window")
    return np.asarray(raw), np.asarray(targets)


def fit_from_labels(labels_path: str | Path = DEFAULT_LABELS,
                    audio_root: str | Path = DEFAULT_AUDIO_ROOT,
                    split_path: str | Path = DEFAULT_SPLIT,
                    heads_path: str | Path = DEFAULT_HEADS,
                    train_split_path: str | Path = DEFAULT_TRAIN_SPLIT
                    ) -> DCalibrator:
    """Validate calibration inputs, score raw d, and fit the calibrator."""
    from .train import Heads, sha256_file

    problems = check_labels(labels_path, split_path, audio_root)
    if problems:
        raise ValueError("calibration inputs rejected:\n  " + "\n  ".join(problems))
    heads = Heads.load(heads_path)
    if heads.n_train < 2 or not isinstance(heads.encoder_layers, int):
        raise ValueError("heads file does not record a trained model and layer count")
    if not heads.train_split_sha256 or heads.train_split_sha256 != sha256_file(train_split_path):
        raise ValueError("heads were not trained on the current train split")
    raw, targets = raw_scores_for_labels(
        labels_path, audio_root, heads.encoder_layers
    )
    return fit(raw, targets)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m groutx.isotonic",
        description="Fit the A9 isotonic distress calibrator on calibration labels only.",
    )
    parser.add_argument("--labels", type=Path, default=DEFAULT_LABELS)
    parser.add_argument("--split", type=Path, default=DEFAULT_SPLIT)
    parser.add_argument("--audio", type=Path, default=DEFAULT_AUDIO_ROOT)
    parser.add_argument("--heads", type=Path, default=DEFAULT_HEADS)
    parser.add_argument("--train-split", type=Path, default=DEFAULT_TRAIN_SPLIT)
    parser.add_argument("--out", type=Path, default=D_CALIBRATOR_PATH)
    args = parser.parse_args(argv)
    try:
        calibrator = fit_from_labels(
            args.labels, args.audio, args.split, args.heads, args.train_split
        )
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"A9 calibration stopped: {exc}", file=sys.stderr)
        return 2
    calibrator.save(args.out)
    print(f"calibrator fitted on {calibrator.n_fit} calibration rows -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
