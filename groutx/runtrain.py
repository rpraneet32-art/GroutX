"""A7 runner: load A6 embeddings + weak labels, fit heads, save models/heads.joblib.

Reads:
  data/labels/train_windows.csv  — one row per window (path, t, arousal, valence, state, speaker)
  data/embeddings/               — one .npz per clip (produced by groutx.embed)

Joins on the clip key recorded in each .npz (the ``path`` array inside).
Rows whose embedding file is missing are skipped with a count.

    python -m groutx.runtrain                     # fit and save
    python -m groutx.runtrain --dry-run           # print alignment stats, don't fit
    python -m groutx.runtrain --labels <path>     # use a custom label file
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

ROOT: Path = Path(__file__).resolve().parent.parent
EMBED_DIR: Path = ROOT / "data" / "embeddings"
LABELS_PATH: Path = ROOT / "data" / "labels" / "train_windows.csv"
SPLIT_PATH: Path = ROOT / "data" / "splits" / "train.csv"
HEADS_PATH: Path = ROOT / "models" / "heads.joblib"


def _load_labels(labels_path: Path) -> dict[str, dict]:
    """Return a mapping from (clip_path, t) → label row."""
    rows: dict[tuple[str, int], dict] = {}
    with open(labels_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            key = (row["path"].strip(), int(row["t"]))
            rows[key] = row
    return rows


def _embedding_files(embed_dir: Path) -> list[Path]:
    return sorted(embed_dir.glob("*.npz"))


def _load_embedding(npz_path: Path):
    """Load one .npz; returns (clip_path, vectors ndarray)."""
    with np.load(npz_path, allow_pickle=False) as data:
        clip_path = str(data["path"])
        vectors = np.asarray(data["vectors"], dtype=np.float32)
    return clip_path, vectors


def build_dataset(
    labels: dict[tuple[str, int], dict],
    embed_dir: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[Path]]:
    """Stack embedding rows that have a matching label.

    Returns (X, arousal, valence, state, used_npz_paths).
    """
    npz_files = _embedding_files(embed_dir)
    if not npz_files:
        raise FileNotFoundError(f"no .npz files found in {embed_dir}")

    xs, arousals, valences, states, used = [], [], [], [], []
    skipped_no_label = 0
    skipped_bad_npz = 0

    for npz in npz_files:
        try:
            clip_path, vectors = _load_embedding(npz)
        except Exception as exc:
            print(f"[runtrain] skip {npz.name}: {exc}", file=sys.stderr)
            skipped_bad_npz += 1
            continue

        for w_idx in range(vectors.shape[0]):
            key = (clip_path, w_idx)
            label = labels.get(key)
            if label is None:
                skipped_no_label += 1
                continue
            xs.append(vectors[w_idx])
            arousals.append(float(label["arousal"]))
            valences.append(float(label["valence"]))
            states.append(int(label["state"]))
            used.append(npz)

    if skipped_no_label:
        print(f"[runtrain] skipped {skipped_no_label} windows with no label", file=sys.stderr)
    if skipped_bad_npz:
        print(f"[runtrain] skipped {skipped_bad_npz} .npz files that could not be loaded", file=sys.stderr)

    if not xs:
        raise ValueError("no embedding rows matched a label row")

    return (
        np.stack(xs, axis=0),
        np.array(arousals, dtype=np.float32),
        np.array(valences, dtype=np.float32),
        np.array(states, dtype=np.int64),
        list(dict.fromkeys(used)),  # unique, order-preserving
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m groutx.runtrain")
    parser.add_argument("--labels", default=str(LABELS_PATH))
    parser.add_argument("--embeddings", default=str(EMBED_DIR))
    parser.add_argument("--split", default=str(SPLIT_PATH))
    parser.add_argument("--out", default=str(HEADS_PATH))
    parser.add_argument("--dry-run", action="store_true",
                        help="print alignment stats without fitting")
    args = parser.parse_args(argv if argv is not None else sys.argv[1:])

    labels_path = Path(args.labels)
    embed_dir = Path(args.embeddings)

    if not labels_path.is_file():
        print(f"labels missing: {labels_path}\nRun: python -m groutx.mklabels", file=sys.stderr)
        return 2
    if not embed_dir.is_dir() or not any(embed_dir.glob("*.npz")):
        print(f"no embeddings in: {embed_dir}\nRun: python -m groutx.embed", file=sys.stderr)
        return 2

    print(f"loading labels from {labels_path} ...", flush=True)
    labels = _load_labels(labels_path)
    print(f"  {len(labels)} label rows loaded")

    print(f"loading embeddings from {embed_dir} ...", flush=True)
    X, arousal, valence, state, used_npz = build_dataset(labels, embed_dir)
    print(f"  X shape: {X.shape}, clips used: {len(used_npz)}")

    if args.dry_run:
        import collections
        state_counts = collections.Counter(state.tolist())
        print("state distribution:", dict(sorted(state_counts.items())))
        print("dry run complete — no fit performed")
        return 0

    from groutx.train import fit

    print("fitting heads ...", flush=True)
    split_path = Path(args.split) if Path(args.split).is_file() else None
    heads = fit(
        X, arousal, valence, state,
        train_split_path=split_path,
        embedding_paths=used_npz if split_path else None,
    )
    out_path = Path(args.out)
    heads.save(out_path)
    print(f"saved: {out_path}  (n_train={heads.n_train})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
