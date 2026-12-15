"""A8: score the trained heads on the calibration split.

Run after A7 has produced ``models/heads.joblib`` and C has supplied the
calibration labels and audio:

    python -m eval.dev_run

This command reads only the calibration split. It never reads final_test.csv.
It reads the encoder layer count from the heads file. The heads must record a
train split hash and pipeline that match this checkout. If they do not, the
command stops; it never guesses a missing value.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

from groutx.calibrate import check_labels, ccc, read_labels, uar
from groutx.embed import (
    CALIBRATION_EMBEDDINGS_PATH,
    EMBEDDING_PIPELINE,
    cached_embedding,
    embed_dataset_clip,
    load_calibration_embeddings,
)
from groutx.train import HEADS_PATH, Heads, sha256_file


def evaluate(labels_path: str | Path, split_path: str | Path,
             audio_root: str | Path, heads_path: str | Path,
             train_split_path: str | Path,
             embedding_cache_path: str | Path | None = CALIBRATION_EMBEDDINGS_PATH,
             ) -> tuple[int, float, float, float]:
    """Return sample count and calibration CCC/UAR for the trained heads."""
    problems = check_labels(labels_path, split_path, audio_root)
    if problems:
        raise ValueError("calibration inputs rejected:\n  " + "\n  ".join(problems))

    labels = read_labels(labels_path)
    heads = Heads.load(heads_path)
    if heads.n_train < 2:
        raise ValueError("heads file does not record a trained model")
    if not isinstance(heads.encoder_layers, int) or heads.encoder_layers < 1:
        raise ValueError(
            "heads do not record a positive encoder layer count, so their "
            "provenance cannot be verified"
        )
    expected_split_hash = sha256_file(train_split_path)
    if not heads.train_split_sha256:
        raise ValueError(
            "heads do not record a train split, so their provenance cannot be verified"
        )
    if heads.train_split_sha256 != expected_split_hash:
        raise ValueError("heads were not recorded as trained on the current train split")
    layers = heads.encoder_layers
    if heads.embedding_pipeline != EMBEDDING_PIPELINE:
        raise ValueError("heads use a different or unrecorded embedding pipeline")
    trained_states = set(map(int, heads.state.classes_))
    if trained_states != set(range(5)):
        raise ValueError(
            "trained state head must include all five states; "
            f"found: {sorted(trained_states)}"
        )
    root = Path(audio_root)
    truth_a: list[float] = []
    pred_a: list[float] = []
    truth_v: list[float] = []
    pred_v: list[float] = []
    truth_s: list[int] = []
    pred_s: list[int] = []
    embedding_cache = load_calibration_embeddings(embedding_cache_path, layers)

    for name, items in labels.items():
        audio_path = root / name
        embedded = cached_embedding(name, audio_path, layers, embedding_cache)
        if embedded is None:
            embedded = embed_dataset_clip(audio_path, layers=layers)
        predictions = heads.predict(embedded.vectors)
        seen: set[int] = set()
        for item in items:
            timestamp = item["t"]
            if not math.isfinite(timestamp):
                raise ValueError(f"non-finite timestamp in {name}")
            index = round(timestamp / embedded.hop_s)
            window_t = index * embedded.hop_s
            if not math.isclose(timestamp, window_t, rel_tol=0.0, abs_tol=1e-6):
                raise ValueError(
                    f"label time {timestamp} in {name} is not on the "
                    f"{embedded.hop_s:g}-second embedding grid"
                )
            if index < 0 or index >= len(embedded):
                raise ValueError(
                    f"label at t={timestamp} in {name} has no matching "
                    "embedding window; A6 must cover every scored label"
                )
            if index in seen:
                raise ValueError(f"duplicate label time {timestamp} in {name}")
            seen.add(index)
            values = (item["arousal"], item["valence"])
            if not all(math.isfinite(value) and -1.0 <= value <= 1.0
                       for value in values):
                raise ValueError(
                    f"arousal and valence targets in {name} at t={timestamp} "
                    "must be finite and in -1..1"
                )
            state = int(item["state"])
            if state not in range(5):
                raise ValueError(f"state outside 0..4 in {name} at t={timestamp}")
            truth_a.append(item["arousal"])
            pred_a.append(float(predictions.arousal[index]))
            truth_v.append(item["valence"])
            pred_v.append(float(predictions.valence[index]))
            truth_s.append(state)
            pred_s.append(int(predictions.state[index]))

    if not truth_a:
        raise ValueError("no calibration labels matched an audio window")
    missing_states = sorted(set(range(5)) - set(truth_s))
    if missing_states:
        raise ValueError(
            "five-state UAR needs calibration examples for every state; "
            f"missing states: {missing_states}"
        )
    return len(truth_a), ccc(truth_a, pred_a), ccc(truth_v, pred_v), uar(truth_s, pred_s)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate trained heads on calibration data only."
    )
    parser.add_argument("--labels", default="data/labels/calibration.csv")
    parser.add_argument("--split", default="data/splits/calibration.csv")
    parser.add_argument("--train-split", default="data/splits/train.csv")
    parser.add_argument("--audio", default="data/raw")
    parser.add_argument("--heads", type=Path, default=HEADS_PATH)
    args = parser.parse_args(argv)
    try:
        count, score_a, score_v, score_s = evaluate(
            args.labels, args.split, args.audio, args.heads,
            args.train_split
        )
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"A8 evaluation stopped: {exc}", file=sys.stderr)
        return 2

    print(f"calibration samples: {count}")
    print(f"train split SHA256: {sha256_file(args.train_split)}")
    print(f"CCC arousal: {score_a:.3f}")
    print(f"CCC valence: {score_v:.3f}")
    print(f"UAR state: {score_s:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
