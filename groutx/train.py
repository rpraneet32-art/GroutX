"""Work unit A7: train the heads from embedding vectors and labels.

Three heads, one per target:

    arousal  ridge regression,  target -1 .. +1
    valence  ridge regression,  target -1 .. +1
    state    logistic regression, five classes (0 distressed .. 4 neutral)

Input is one row per second: the 1024 numbers from `groutx.embed` and the labels
from C4. The model is saved with joblib in `models/heads.joblib`, which git
ignores, so a fresh clone trains again.

    from groutx.train import fit
    heads = fit(
        X, arousal, valence, state,
        train_split_path="data/splits/train.csv",
        embedding_paths=paths_of_saved_A6_files,
    )
    heads.save()
    got = heads.predict(X_new)

The real fit waits for C2 (audio) and C4 (labels). Until then this file is
tested on made-up arrays. `d`, `u` and `r` are not here: this unit trains the
three targets the plan names for 2.2.

When fitting for A8, pass the exact train split file and the saved A6 files
that built `X`. The fit reads the pipeline and layer count from those files
and hashes the split itself. It does not accept a caller's claim.

Every feature is scaled before the fit, because a dot product of two 1024-d
unit vectors is small and the numbers arrive on different scales per session.
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass
from pathlib import Path
import hashlib

import joblib
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .encoder import EMBED_DIM, ROOT
from .embed import artifact_provenance

HEADS_PATH: Path = ROOT / "models" / "heads.joblib"
STATES: tuple[int, ...] = (0, 1, 2, 3, 4)  # distressed .. neutral
ALPHA: float = 1.0  # ridge strength; C4 can tune it on the calibration split


@dataclass(frozen=True)
class Predictions:
    """One value per row, in the order the rows were given."""

    arousal: np.ndarray  # float, -1 .. +1
    valence: np.ndarray  # float, -1 .. +1
    state: np.ndarray  # int, one of STATES


def check_features(X) -> np.ndarray:
    """One row per second, EMBED_DIM columns, all finite."""
    out = np.asarray(X, dtype=np.float64)
    if out.ndim != 2 or out.shape[1] != EMBED_DIM:
        raise ValueError(f"expected one row per second and {EMBED_DIM} columns, got {out.shape}")
    if not np.isfinite(out).all():
        raise ValueError("features hold a NaN or an infinite number")
    return out


def check_targets(values, n: int, name: str, low: float, high: float) -> np.ndarray:
    """A target for every row, inside its range, and never a NaN."""
    out = np.asarray(values, dtype=np.float64)
    if out.ndim != 1 or out.shape[0] != n:
        raise ValueError(f"{name} needs one value per row ({n}), got {out.shape}")
    if not np.isfinite(out).all():
        raise ValueError(f"{name} holds a NaN or an infinite number")
    if out.min() < low or out.max() > high:
        raise ValueError(f"{name} must be in {low} .. {high}, got {out.min()} .. {out.max()}")
    return out


def check_states(values, n: int) -> np.ndarray:
    """A state for every row, each one of the five states."""
    raw = check_targets(values, n, "state", min(STATES), max(STATES))
    out = np.rint(raw).astype(int)
    if not np.array_equal(raw, out):
        raise ValueError("state must be a whole number")
    unknown = sorted(set(out.tolist()) - set(STATES))
    if unknown:
        raise ValueError(f"state has values outside {STATES}: {unknown}")
    return out


def _regressor(alpha: float) -> Pipeline:
    return Pipeline([("scale", StandardScaler()), ("ridge", Ridge(alpha=alpha))])


def _classifier() -> Pipeline:
    return Pipeline(
        [
            ("scale", StandardScaler()),
            ("logit", LogisticRegression(max_iter=2_000)),
        ]
    )


@dataclass(frozen=True)
class Heads:
    """The three fitted models, ready to predict and to save."""

    arousal: Pipeline
    valence: Pipeline
    state: Pipeline
    n_train: int = 0
    train_split_sha256: str | None = None
    encoder_layers: int | None = None
    embedding_pipeline: str | None = None

    def predict(self, X) -> Predictions:
        """Arousal, valence and state for every row."""
        rows = check_features(X)
        empty = np.zeros(0)
        if rows.shape[0] == 0:
            return Predictions(
                arousal=empty, valence=empty, state=empty.astype(int)
            )
        return Predictions(
            arousal=np.clip(self.arousal.predict(rows), -1.0, 1.0),
            valence=np.clip(self.valence.predict(rows), -1.0, 1.0),
            state=self.state.predict(rows).astype(int),
        )

    def save(self, path: str | Path = HEADS_PATH) -> Path:
        """Write the three models to one joblib file."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "arousal": self.arousal,
                "valence": self.valence,
                "state": self.state,
                "n_train": self.n_train,
                "train_split_sha256": self.train_split_sha256,
                "encoder_layers": self.encoder_layers,
                "embedding_pipeline": self.embedding_pipeline,
            },
            target,
        )
        return target

    @classmethod
    def load(cls, path: str | Path = HEADS_PATH) -> "Heads":
        """Read a file that `save` wrote."""
        target = Path(path)
        if not target.is_file():
            raise FileNotFoundError(
                f"no trained heads at {target}. The real fit waits for C2 and C4; "
                f"until then no shipped model exists."
            )
        got = joblib.load(target)
        return cls(
            arousal=got["arousal"],
            valence=got["valence"],
            state=got["state"],
            n_train=int(got.get("n_train", 0)),
            train_split_sha256=got.get("train_split_sha256"),
            encoder_layers=got.get("encoder_layers"),
            embedding_pipeline=got.get("embedding_pipeline"),
        )


def fit(
    X,
    arousal,
    valence,
    state,
    alpha: float = ALPHA,
    *,
    train_split_path: str | Path | None = None,
    embedding_paths=None,
) -> Heads:
    """Fit the three heads on one row per second.

    The three targets must cover every row. `state` needs at least two classes
    in the data, or a classifier has nothing to choose between.
    """
    rows = check_features(X)
    n = rows.shape[0]
    if n < 2:
        raise ValueError(f"training needs at least 2 rows, got {n}")

    a = check_targets(arousal, n, "arousal", -1.0, 1.0)
    v = check_targets(valence, n, "valence", -1.0, 1.0)
    s = check_states(state, n)
    if np.unique(s).size < 2:
        raise ValueError("state needs at least two classes in the data")

    if (train_split_path is None) != (embedding_paths is None):
        raise ValueError(
            "train_split_path and embedding_paths must be provided together"
        )
    split_hash = None
    layers = None
    pipeline = None
    if train_split_path is not None:
        split_hash = sha256_file(train_split_path)
        pipeline, layers = artifact_provenance(embedding_paths)
    return Heads(
        arousal=_regressor(alpha).fit(rows, a),
        valence=_regressor(alpha).fit(rows, v),
        state=_classifier().fit(rows, s),
        n_train=n,
        train_split_sha256=split_hash,
        encoder_layers=layers,
        embedding_pipeline=pipeline,
    )


def sha256_file(path: str | Path) -> str:
    """Hash a split file so evaluation can verify head provenance."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()
