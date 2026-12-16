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

Optional precompute (saves time after the ratings arrive):

    python -m groutx.isotonic --precompute
"""

from __future__ import annotations

import argparse
import csv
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
DEFAULT_TEMPLATE: Path = ROOT / "data" / "labels" / "calibration.template.csv"
DEFAULT_RAW_CACHE: Path = ROOT / "models" / "calibration_raw_d.joblib"
TARGET_NAME: str = "state==0"


class DCalibrator:
    """Isotonic map from raw ``d`` (0..1) to a calibrated distress probability."""

    def __init__(self, iso: IsotonicRegression, n_fit: int,
                 target: str = TARGET_NAME,
                 source: str = "random-d") -> None:
        self.iso = iso
        self.n_fit = int(n_fit)
        self.target = target
        # Which raw score this map was fitted on. A map is used only on its
        # own score, because a map for another score gives wrong values.
        self.source = source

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
            {"iso": self.iso, "n_fit": self.n_fit, "target": self.target,
             "source": self.source},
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
            source=got.get("source", "random-d"),
        )


def fit(raw_d, targets, *, target: str = TARGET_NAME,
        source: str = "random-d") -> DCalibrator:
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
    return DCalibrator(iso=iso, n_fit=raw.size, target=target, source=source)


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


def _load_raw_cache(path: str | Path, layers: int, seed: int,
                    source: str = "random-d") -> dict | None:
    """Return cached scores when the file matches the layer count, seed and score."""
    target = Path(path)
    if not target.is_file():
        return None
    try:
        got = joblib.load(target)
    except Exception:
        return None
    if not isinstance(got, dict):
        return None
    if got.get("layers") != layers or got.get("seed") != seed:
        return None
    if got.get("source", "random-d") != source:
        return None
    scores = got.get("scores")
    return scores if isinstance(scores, dict) else None


def calibration_paths(template_path: str | Path = DEFAULT_TEMPLATE) -> list[str]:
    """Return the unique calibration clip paths in the rating template."""
    with open(template_path, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or "path" not in reader.fieldnames:
            raise ValueError(f"{template_path}: missing path column")
        paths = sorted({row["path"].strip() for row in reader if row["path"].strip()})
    if not paths:
        raise ValueError(f"{template_path}: no clip paths")
    return paths


def precompute_raw_scores(
    audio_root: str | Path = DEFAULT_AUDIO_ROOT,
    layers: int = 24, seed: int = 22,
    out: str | Path = DEFAULT_RAW_CACHE,
    template_path: str | Path = DEFAULT_TEMPLATE,
    progress: bool = True,
    embedding_out: str | Path | None = None,
    heads_path: str | Path = DEFAULT_HEADS,
) -> Path:
    """Score calibration clips and save both raw d and embedding caches."""
    from .embed import (
        CALIBRATION_EMBEDDINGS_PATH,
        embed_dataset_clip,
        embedding_cache_entry,
        save_calibration_embeddings,
    )
    from .heads import SCORE_SOURCE_HEADS
    from .train import Heads

    root = Path(audio_root)
    paths = calibration_paths(template_path)
    heads = Heads.load(heads_path)
    proba_col = [int(c) for c in heads.state.classes_].index(0)
    scores: dict[tuple[str, int], float] = {}
    clips: dict[str, dict] = {}
    for number, name in enumerate(paths, start=1):
        audio_path = root / name
        if not audio_path.is_file():
            raise FileNotFoundError(f"calibration audio missing: {audio_path}")
        embedded = embed_dataset_clip(audio_path, layers=layers)
        if len(embedded) == 0:
            raise ValueError(f"no model windows for {name}")
        proba = np.asarray(heads.state.predict_proba(embedded.vectors), dtype=float)
        for index in range(len(embedded.vectors)):
            scores[(name, index)] = round(float(proba[index, proba_col]), 6)
        clips[name] = embedding_cache_entry(embedded.vectors, audio_path)
        if progress:
            print(f"raw d: {number}/{len(paths)} {name} ({len(embedded)} windows)",
                  flush=True)
    target = Path(out)
    target.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"layers": layers, "seed": seed,
                 "source": SCORE_SOURCE_HEADS, "scores": scores}, target)
    save_calibration_embeddings(
        clips, layers,
        out=embedding_out if embedding_out is not None else CALIBRATION_EMBEDDINGS_PATH,
    )
    return target


def raw_scores_for_labels(labels_path: str | Path, audio_root: str | Path,
                          layers: int, seed: int = 22,
                          cache_path: str | Path | None = DEFAULT_RAW_CACHE,
                          heads_path: str | Path = DEFAULT_HEADS,
                          ) -> tuple[np.ndarray, np.ndarray]:
    """Compute raw d scores and state==0 targets for calibration labels."""
    from .heads import SCORE_SOURCE_HEADS, RealRows

    grouped = read_labels(labels_path)
    root = Path(audio_root)
    keys: list[tuple[str, int]] = []
    targets: list[float] = []
    for name in sorted(grouped):
        for item in sorted(grouped[name], key=lambda value: value["t"]):
            keys.append((name, int(round(item["t"]))))
            targets.append(1.0 if int(item["state"]) == 0 else 0.0)
    if not keys:
        raise ValueError("no calibration labels matched a model window")

    cached = (_load_raw_cache(cache_path, layers, seed, SCORE_SOURCE_HEADS)
              if cache_path else None)
    if cached is not None and all(key in cached for key in keys):
        return np.asarray([float(cached[key]) for key in keys]), np.asarray(targets)

    source = RealRows(consent_response="CONFIRMED", layers=layers, seed=seed,
                      calibrator_path=None, heads_path=heads_path)
    raw: list[float] = []
    for name in sorted(grouped):
        rows = {int(round(row.t)): row for row in source.rows_from_file(str(root / name))}
        for item in sorted(grouped[name], key=lambda value: value["t"]):
            index = int(round(item["t"]))
            if index not in rows:
                raise ValueError(f"no model window for {name} at t={item['t']}")
            raw.append(float(rows[index].d))
    return np.asarray(raw), np.asarray(targets)


def fit_with_scores(labels_path: str | Path = DEFAULT_LABELS,
                    audio_root: str | Path = DEFAULT_AUDIO_ROOT,
                    split_path: str | Path = DEFAULT_SPLIT,
                    heads_path: str | Path = DEFAULT_HEADS,
                    train_split_path: str | Path = DEFAULT_TRAIN_SPLIT,
                    cache_path: str | Path | None = DEFAULT_RAW_CACHE
                    ) -> tuple[DCalibrator, np.ndarray, np.ndarray]:
    """Validate inputs, score raw d, fit, and return raw scores and targets."""
    from .train import Heads, sha256_file

    problems = check_labels(labels_path, split_path, audio_root)
    if problems:
        raise ValueError("calibration inputs rejected:\n  " + "\n  ".join(problems))
    heads = Heads.load(heads_path)
    if heads.n_train < 2 or not isinstance(heads.encoder_layers, int):
        raise ValueError("heads file does not record a trained model and layer count")
    if not heads.train_split_sha256 or heads.train_split_sha256 != sha256_file(train_split_path):
        raise ValueError("heads were not trained on the current train split")
    from .heads import SCORE_SOURCE_HEADS

    raw, targets = raw_scores_for_labels(
        labels_path, audio_root, heads.encoder_layers, cache_path=cache_path,
        heads_path=heads_path,
    )
    return fit(raw, targets, source=SCORE_SOURCE_HEADS), raw, targets


def fit_from_labels(labels_path: str | Path = DEFAULT_LABELS,
                    audio_root: str | Path = DEFAULT_AUDIO_ROOT,
                    split_path: str | Path = DEFAULT_SPLIT,
                    heads_path: str | Path = DEFAULT_HEADS,
                    train_split_path: str | Path = DEFAULT_TRAIN_SPLIT,
                    cache_path: str | Path | None = DEFAULT_RAW_CACHE
                    ) -> DCalibrator:
    """Validate calibration inputs, score raw d, and fit the calibrator."""
    calibrator, _, _ = fit_with_scores(
        labels_path, audio_root, split_path, heads_path, train_split_path,
        cache_path=cache_path,
    )
    return calibrator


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
    parser.add_argument("--cache", type=Path, default=DEFAULT_RAW_CACHE)
    parser.add_argument("--precompute", action="store_true",
                        help="score all calibration clips and write the raw d cache")
    args = parser.parse_args(argv)
    if args.precompute:
        try:
            from .train import Heads
            heads = Heads.load(args.heads)
            if not isinstance(heads.encoder_layers, int):
                raise ValueError("heads file does not record a layer count")
            target = precompute_raw_scores(
                args.audio, layers=heads.encoder_layers, out=args.cache,
                heads_path=args.heads,
            )
        except (FileNotFoundError, ValueError, RuntimeError) as exc:
            print(f"A9 precompute stopped: {exc}", file=sys.stderr)
            return 2
        from .embed import CALIBRATION_EMBEDDINGS_PATH
        print(f"raw d cache -> {target}")
        print(f"calibration embeddings -> {CALIBRATION_EMBEDDINGS_PATH}")
        return 0
    try:
        calibrator, raw, targets = fit_with_scores(
            args.labels, args.audio, args.split, args.heads, args.train_split,
            cache_path=args.cache,
        )
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"A9 calibration stopped: {exc}", file=sys.stderr)
        return 2
    calibrator.save(args.out)
    print(f"calibrator fitted on {calibrator.n_fit} calibration rows -> {args.out}")
    probs = calibrator.predict(raw)
    print("reliability on calibration (predicted vs observed):")
    print(f"{'bin':>4} {'count':>5} {'pred':>7} {'observed':>8}")
    for index, row in enumerate(reliability(targets, probs), start=1):
        pred = "-" if row["mean_pred"] is None else f"{row['mean_pred']:.3f}"
        obs = "-" if row["observed"] is None else f"{row['observed']:.3f}"
        print(f"{index:>4} {row['count']:>5} {pred:>7} {obs:>8}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
