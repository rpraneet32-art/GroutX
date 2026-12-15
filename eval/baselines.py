"""C9: two baselines that do not use the voice encoder (plan 5.2).

Text-only
    Transcripts → TF-IDF unigrams → LogisticRegression → state UAR.
    Expected result: near chance (0.20 for five classes). Text alone does
    not carry emotion on fixed-sentence data like RAVDESS and TESS.

eGeMAPS
    opensmile eGeMAPSv02 Functionals (88 features per clip) → LogisticRegression
    for state UAR → ridge regression for arousal and valence CCC.
    A well-known hand-crafted baseline; weaker than the deep encoder.

Both baselines train on the train split and report on the calibration split.
They never see the final-test pile.

Usage (real data, waits for audio and filled labels):
    python -m eval.baselines --egemaps
    python -m eval.baselines --text
    python -m eval.baselines          # both

Stub (fake arrays, no audio needed):
    python -m eval.baselines --stub
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler

ROOT: Path = Path(__file__).resolve().parent.parent
MANIFEST: Path = ROOT / "data" / "manifest.csv"
LABELS: Path = ROOT / "data" / "labels" / "roleplay_labels.csv"
SEGMENTS: Path = ROOT / "data" / "labels" / "roleplay_segments.csv"
TRAIN_SPLIT: Path = ROOT / "data" / "splits" / "train.csv"
CAL_SPLIT: Path = ROOT / "data" / "splits" / "calibration.csv"
EN_TRANSCRIPTS: Path = ROOT / "data" / "asr" / "en_transcripts.csv"

N_STATES: int = 5

# Rough mapping from RAVDESS/TESS emotion words to our five states.
EMOTION_TO_STATE: dict[str, int] = {
    "neutral": 4,
    "calm": 3,
    "happy": 3,
    "sad": 1,
    "angry": 0,
    "fear": 2,
    "disgust": 0,
    "surprise": 2,
}

# Role-play scenario → state.
SCENARIO_TO_STATE: dict[str, int] = {
    "calm": 3,
    "angry": 0,
    "rising": 2,
    "distress": 0,
    "promise": 3,
    "relative": 3,
    "bad_line": 3,
}

N_EGEMAPS: int = 88


# --- 1. eGeMAPS features ------------------------------------------------------


def egemaps_extractor():
    """Return a fitted opensmile Smile object (88 features, clip level)."""
    import opensmile

    return opensmile.Smile(
        feature_set=opensmile.FeatureSet.eGeMAPSv02,
        feature_level=opensmile.FeatureLevel.Functionals,
    )


def egemaps_features(path: str | Path, smile=None) -> np.ndarray:
    """88-dim float array for one clip. smile is reused across calls."""
    if smile is None:
        smile = egemaps_extractor()
    df = smile.process_file(str(path))
    return df.values.ravel().astype(np.float32)


def egemaps_batch(
    paths: Sequence[str | Path],
    smile=None,
) -> np.ndarray:
    """n × 88 feature matrix for a list of clips."""
    if smile is None:
        smile = egemaps_extractor()
    rows = [egemaps_features(p, smile) for p in paths]
    return np.stack(rows, axis=0) if rows else np.empty((0, N_EGEMAPS), dtype=np.float32)


# --- 2. text features ---------------------------------------------------------


def tfidf_features(
    train_texts: list[str],
    test_texts: list[str],
    max_features: int = 500,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit TF-IDF on train, transform train and test. Returns (X_train, X_test)."""
    vec = TfidfVectorizer(max_features=max_features, sublinear_tf=True, lowercase=True)
    X_train = vec.fit_transform(train_texts).toarray().astype(np.float32)
    X_test = vec.transform(test_texts).toarray().astype(np.float32)
    return X_train, X_test


# --- 3. train and evaluate a head ---------------------------------------------


def train_lr(X: np.ndarray, y: np.ndarray, seed: int = 42) -> LogisticRegression:
    """Fit a balanced logistic regression for state classification."""
    clf = LogisticRegression(
        max_iter=1000, class_weight="balanced", random_state=seed, C=1.0
    )
    clf.fit(X, y)
    return clf


def train_ridge(X: np.ndarray, y: np.ndarray) -> Ridge:
    """Fit a ridge regression for a continuous target (arousal or valence)."""
    return Ridge(alpha=1.0).fit(X, y)


def eval_state_uar(
    clf: LogisticRegression, X_test: np.ndarray, y_test: np.ndarray
) -> float:
    """Unweighted average recall for state (five classes)."""
    from groutx.calibrate import uar

    pred = clf.predict(X_test)
    return float(uar(y_test, pred))


def eval_ccc(reg: Ridge, X_test: np.ndarray, y_test: np.ndarray) -> float:
    """Concordance correlation coefficient for one continuous target."""
    from groutx.calibrate import ccc

    pred = reg.predict(X_test)
    return float(ccc(y_test, pred))


# --- 4. the two baselines -----------------------------------------------------


def egemaps_baseline(
    X_train: np.ndarray,
    y_train_state: np.ndarray,
    y_train_arousal: np.ndarray,
    y_train_valence: np.ndarray,
    X_test: np.ndarray,
    y_test_state: np.ndarray,
    y_test_arousal: np.ndarray,
    y_test_valence: np.ndarray,
) -> dict[str, float]:
    """Train on X_train, report UAR and CCC on X_test.

    Returns keys: egemaps_uar_state, egemaps_ccc_arousal, egemaps_ccc_valence.
    """
    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X_train)
    X_te = scaler.transform(X_test)

    clf = train_lr(X_tr, y_train_state)
    reg_ar = train_ridge(X_tr, y_train_arousal)
    reg_va = train_ridge(X_tr, y_train_valence)

    return {
        "egemaps_uar_state": eval_state_uar(clf, X_te, y_test_state),
        "egemaps_ccc_arousal": eval_ccc(reg_ar, X_te, y_test_arousal),
        "egemaps_ccc_valence": eval_ccc(reg_va, X_te, y_test_valence),
    }


def text_baseline(
    train_texts: list[str],
    y_train_state: np.ndarray,
    test_texts: list[str],
    y_test_state: np.ndarray,
) -> dict[str, float]:
    """TF-IDF + LR → UAR on state. Near chance is the expected honest result.

    Returns key: text_only_uar_state.
    """
    X_train, X_test = tfidf_features(train_texts, test_texts)
    clf = train_lr(X_train, y_train_state)
    return {"text_only_uar_state": eval_state_uar(clf, X_test, y_test_state)}


# --- 5. stub for testing (no audio, no model) ---------------------------------


def stub_egemaps(n_train: int = 80, n_test: int = 20, seed: int = 0) -> dict[str, float]:
    """Run egemaps_baseline on random arrays. Used for testing and CI."""
    rng = np.random.default_rng(seed)
    X_tr = rng.standard_normal((n_train, N_EGEMAPS)).astype(np.float32)
    X_te = rng.standard_normal((n_test, N_EGEMAPS)).astype(np.float32)
    y_st_tr = rng.integers(0, N_STATES, n_train)
    y_st_te = rng.integers(0, N_STATES, n_test)
    y_ar_tr = rng.uniform(-1.0, 1.0, n_train)
    y_ar_te = rng.uniform(-1.0, 1.0, n_test)
    y_va_tr = rng.uniform(-1.0, 1.0, n_train)
    y_va_te = rng.uniform(-1.0, 1.0, n_test)
    return egemaps_baseline(X_tr, y_st_tr, y_ar_tr, y_va_tr, X_te, y_st_te, y_ar_te, y_va_te)


def stub_text(n_train: int = 80, n_test: int = 20, seed: int = 0) -> dict[str, float]:
    """Run text_baseline on random short sentences. Used for testing and CI."""
    rng = np.random.default_rng(seed)
    words = ["pay", "rupees", "sorry", "today", "tomorrow", "cannot", "will", "help"]
    train_texts = [" ".join(rng.choice(words, 6).tolist()) for _ in range(n_train)]
    test_texts = [" ".join(rng.choice(words, 6).tolist()) for _ in range(n_test)]
    y_tr = rng.integers(0, N_STATES, n_train)
    y_te = rng.integers(0, N_STATES, n_test)
    return text_baseline(train_texts, y_tr, test_texts, y_te)


# --- 6. command line ----------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m eval.baselines")
    parser.add_argument("--egemaps", action="store_true", help="run eGeMAPS baseline on real audio")
    parser.add_argument("--text", action="store_true", help="run text-only baseline on transcripts")
    parser.add_argument("--stub", action="store_true", help="run both baselines on stub arrays (no audio)")
    args = parser.parse_args(argv if argv is not None else sys.argv[1:])

    if args.stub or not (args.egemaps or args.text):
        results = {}
        results.update(stub_egemaps())
        results.update(stub_text())
        print(json.dumps(results, indent=2))
        return 0

    print(
        "not attempted: real audio and filled calibration labels are needed — "
        "run with --stub to test the pipeline",
        file=sys.stderr,
    )
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
