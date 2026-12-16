"""C8: build eval/metrics_inputs.json from A7 predictions plus pitch attacks.

The default command uses stub arrays. The real command scores final-test labels
only after the scoring pipeline is frozen and the caller confirms that release.

    python -m eval.prepare_inputs              # stub, writes eval/metrics_inputs.json
    python -m eval.prepare_inputs --real --confirm-final-test

Pitch attacks applied:
    +20 pct frequency  n_steps = +3.16 semitones
    -20 pct frequency  n_steps = -3.86 semitones
Prosody flattening: not attempted.
Content-swap: not attempted (needs two clips of the same script).

The output file is JSON:
    {
      "arousal": {"truth": [...], "pred": [...]},
      "valence": {"truth": [...], "pred": [...]},
      "state":   {"truth": [...], "pred": [...]},
      "attack":  {
        "pitch_up_steps": 3.16,
        "pitch_down_steps": -3.86,
        "delta_uar_pitch_up": ...,
        "delta_uar_pitch_down": ...,
        "flip_rate_pitch_up": ...,
        "flip_rate_pitch_down": ...
      }
    }

Run python -m eval.run_metrics --input eval/metrics_inputs.json next.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

from eval.falsify import pitch_shift
from groutx import audio
from groutx.calibrate import check_labels, read_labels, uar
from groutx.embed import ACTED_CLIP_MAX_S, embed_windows
from groutx.encoder import load as load_encoder
from groutx.train import HEADS_PATH, Heads, sha256_file

ROOT: Path = Path(__file__).resolve().parent.parent
INPUTS_PATH: Path = ROOT / "eval" / "metrics_inputs.json"

PITCH_UP_STEPS: float = 3.16
PITCH_DOWN_STEPS: float = -3.86
N_STATES: int = 5


def _stub_base(n: int, rng: np.random.Generator) -> dict:
    """Random clean predictions for n clips — no model needed."""
    truth_state = rng.integers(0, N_STATES, n)
    pred_state = rng.integers(0, N_STATES, n)
    truth_ar = rng.uniform(-1.0, 1.0, n)
    pred_ar = np.clip(truth_ar + rng.normal(0, 0.15, n), -1.0, 1.0)
    truth_va = rng.uniform(-1.0, 1.0, n)
    pred_va = np.clip(truth_va + rng.normal(0, 0.15, n), -1.0, 1.0)
    return {
        "truth_state": truth_state,
        "pred_state": pred_state,
        "truth_arousal": truth_ar,
        "pred_arousal": pred_ar,
        "truth_valence": truth_va,
        "pred_valence": pred_va,
    }


def _attacked_state(
    pred: np.ndarray, rng: np.random.Generator, flip_prob: float = 0.10
) -> np.ndarray:
    """Simulate an attacked prediction: each label flips with flip_prob."""
    out = pred.copy()
    mask = rng.random(len(pred)) < flip_prob
    if mask.any():
        out[mask] = rng.integers(0, N_STATES, int(mask.sum()))
    return out


def delta_uar_and_flip(
    truth: np.ndarray,
    pred_clean: np.ndarray,
    pred_attack: np.ndarray,
) -> tuple[float, float]:
    """ΔUAR = UAR(clean) − UAR(attacked). flip_rate = share of changed predictions.

    A larger ΔUAR means the attack hurt accuracy more. A higher flip_rate means
    the attack changed more labels — a sign the model is sensitive to pitch.
    """
    clean = uar(truth, pred_clean)
    attacked = uar(truth, pred_attack)
    flip_rate = float(np.mean(pred_clean != pred_attack))
    return float(clean - attacked), flip_rate


def build_stub(n: int = 60, seed: int = 42) -> dict:
    """Fake metrics_inputs.json for n clips. No model, no audio.

    Use this to test the whole pipeline before A7 is ready.
    """
    rng = np.random.default_rng(seed)
    base = _stub_base(n, rng)

    pred_up = _attacked_state(base["pred_state"], rng, flip_prob=0.12)
    pred_down = _attacked_state(base["pred_state"], rng, flip_prob=0.09)

    delta_up, flip_up = delta_uar_and_flip(base["truth_state"], base["pred_state"], pred_up)
    delta_down, flip_down = delta_uar_and_flip(base["truth_state"], base["pred_state"], pred_down)

    return {
        "arousal": {
            "truth": base["truth_arousal"].tolist(),
            "pred": base["pred_arousal"].tolist(),
        },
        "valence": {
            "truth": base["truth_valence"].tolist(),
            "pred": base["pred_valence"].tolist(),
        },
        "state": {
            "truth": [int(x) for x in base["truth_state"]],
            "pred": [int(x) for x in base["pred_state"]],
        },
        "attack": {
            "note": "stub arrays; real numbers wait for A7 heads.joblib",
            "pitch_up_steps": PITCH_UP_STEPS,
            "pitch_down_steps": PITCH_DOWN_STEPS,
            "prosody_flattening": "not attempted",
            "content_swap": "not attempted",
            "delta_uar_pitch_up": round(delta_up, 4),
            "delta_uar_pitch_down": round(delta_down, 4),
            "flip_rate_pitch_up": round(flip_up, 4),
            "flip_rate_pitch_down": round(flip_down, 4),
        },
    }


def write_inputs(sections: dict, path: Path = INPUTS_PATH) -> Path:
    """Write the JSON input file for run_metrics."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(sections, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def _check_heads(heads: Heads, train_split_path: str | Path) -> int:
    """Check that final scoring uses the trained A7 model from this train split."""
    if heads.n_train < 2:
        raise ValueError("heads file does not record a trained A7 model")
    if not isinstance(heads.encoder_layers, int) or heads.encoder_layers < 1:
        raise ValueError("heads do not record a positive encoder layer count")
    if not heads.train_split_sha256:
        raise ValueError("heads do not record the train split used for fitting")
    if heads.train_split_sha256 != sha256_file(train_split_path):
        raise ValueError("heads were not trained on the current train split")

    from groutx.embed import EMBEDDING_PIPELINE

    if heads.embedding_pipeline != EMBEDDING_PIPELINE:
        raise ValueError("heads use a different or unrecorded embedding pipeline")
    trained_states = set(map(int, heads.state.classes_))
    if trained_states != set(range(N_STATES)):
        raise ValueError(
            "trained state head must include all five states; "
            f"found: {sorted(trained_states)}"
        )
    return heads.encoder_layers


def _final_split(split_path: str | Path) -> dict[str, dict[str, str]]:
    """Read and validate the frozen final-test manifest."""
    with open(split_path, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        required = {"file_name", "speaker_id", "pile", "language"}
        missing = sorted(required - set(reader.fieldnames or ()))
        if missing:
            raise ValueError(
                f"{split_path}: final split needs columns: {', '.join(missing)}"
            )
        rows = list(reader)
    if not rows:
        raise ValueError(f"{split_path}: final-test split is empty")
    if any(row["pile"].strip() != "final_test" for row in rows):
        raise ValueError(f"{split_path}: contains rows outside the final-test pile")

    result: dict[str, dict[str, str]] = {}
    for row in rows:
        filename = row["file_name"].strip().replace("\\", "/")
        if not filename:
            raise ValueError(f"{split_path}: blank final-test file name")
        name = filename if filename.startswith("roleplay/") else f"roleplay/{filename}"
        if name in result or name.count("/") != 1:
            raise ValueError(f"{split_path}: invalid or duplicate final-test file name")
        result[name] = {
            "speaker": row["speaker_id"].strip(),
            "language": row["language"].strip(),
        }
    return result


def _embed_signal(signal: np.ndarray, encoder, indices=None) -> np.ndarray:
    """Embed clean or pitch-shifted windows using A6's dataset window rules."""
    if len(signal) <= ACTED_CLIP_MAX_S * audio.SAMPLE_RATE:
        if len(signal) < audio.WINDOW_SAMPLES:
            window = np.pad(
                signal, (0, audio.WINDOW_SAMPLES - len(signal)), mode="constant"
            )
        else:
            start = (len(signal) - audio.WINDOW_SAMPLES) // 2
            window = signal[start : start + audio.WINDOW_SAMPLES]
        windows = np.asarray(window, dtype=np.float32)[None, :]
    elif indices is None:
        windows = audio.windows(signal)
    else:
        starts = np.asarray(indices, dtype=int) * audio.HOP_SAMPLES
        picks = starts[:, None] + np.arange(audio.WINDOW_SAMPLES)[None, :]
        windows = signal[picks]
    return embed_windows(windows, encoder=encoder)


def build_real(
    labels_path: str | Path = "data/labels/final_test.csv",
    split_path: str | Path = "data/splits/final_test.csv",
    audio_root: str | Path = "data/raw",
    heads_path: str | Path = HEADS_PATH,
    train_split_path: str | Path = "data/splits/train.csv",
    *,
    confirm_final_test: bool = False,
) -> dict:
    """Build final-test metrics inputs without fitting or tuning on the split.

    Call only after the scoring pipeline is frozen. The supplied labels must
    contain final-test files only; the frozen split is used as an allowlist.
    """
    if not confirm_final_test:
        raise ValueError(
            "final-test scoring requires explicit confirmation after pipeline freeze"
        )
    split = _final_split(split_path)

    # Validate the frozen model and encoder before opening the held-out labels.
    heads = Heads.load(heads_path)
    layers = _check_heads(heads, train_split_path)
    encoder = load_encoder(layers)

    problems = check_labels(labels_path, split_path, audio_root)
    if problems:
        raise ValueError("final-test inputs rejected:\n  " + "\n  ".join(problems))

    labels = read_labels(labels_path)
    unknown = sorted(set(labels) - set(split))
    absent = sorted(set(split) - set(labels))
    if unknown:
        raise ValueError(
            "labels contain files outside final_test.csv: " + ", ".join(unknown)
        )
    if absent:
        raise ValueError("final-test labels missing clips: " + ", ".join(absent))
    with open(labels_path, newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            name = row["path"].strip()
            if row["speaker"].strip() != split[name]["speaker"]:
                raise ValueError(f"speaker does not match final split for {name}")

    expected_rows = 3 * len(split)  # three rated segments per final-test clip
    n_labels = sum(map(len, labels.values()))
    irregular_clips = sorted(name for name, items in labels.items() if len(items) != 3)
    if n_labels != expected_rows or irregular_clips:
        detail = (
            "; clips without exactly three segment ratings: "
            + ", ".join(irregular_clips)
            if irregular_clips
            else ""
        )
        raise ValueError(
            f"expected {expected_rows} final-test segment ratings, found {n_labels}"
            + detail
        )

    root = Path(audio_root)
    truth_a: list[float] = []
    pred_a: list[float] = []
    truth_v: list[float] = []
    pred_v: list[float] = []
    truth_s: list[int] = []
    pred_s: list[int] = []
    pred_up: list[int] = []
    pred_down: list[int] = []
    language_groups: list[str] = []

    for name in sorted(split):
        signal = audio.telephony_signal(str(root / name))
        available = (
            1 if len(signal) <= ACTED_CLIP_MAX_S * audio.SAMPLE_RATE
            else audio.n_windows(len(signal))
        )
        seen: set[int] = set()
        clip_items: list[tuple[int, float, float, int]] = []
        for item in labels[name]:
            timestamp = item["t"]
            if not math.isfinite(timestamp):
                raise ValueError(f"non-finite timestamp in {name}")
            index = round(timestamp / audio.HOP_S)
            window_t = index * audio.HOP_S
            if not math.isclose(timestamp, window_t, rel_tol=0.0, abs_tol=1e-6):
                raise ValueError(
                    f"label time {timestamp} in {name} is not on the "
                    f"{audio.HOP_S:g}-second embedding grid"
                )
            if index < 0 or index >= available:
                raise ValueError(f"label at t={timestamp} in {name} has no model window")
            if index in seen:
                raise ValueError(f"duplicate label time {timestamp} in {name}")
            seen.add(index)

            arousal, valence = item["arousal"], item["valence"]
            state = int(item["state"])
            if not all(
                math.isfinite(value) and -1.0 <= value <= 1.0
                for value in (arousal, valence)
            ):
                raise ValueError(
                    f"arousal/valence outside -1..1 in {name} at t={timestamp}"
                )
            if state not in range(N_STATES):
                raise ValueError(f"state outside 0..4 in {name} at t={timestamp}")
            clip_items.append((index, arousal, valence, state))

        indices = list(dict.fromkeys(index for index, *_ in clip_items))
        positions = {index: pos for pos, index in enumerate(indices)}
        clean = heads.predict(_embed_signal(signal, encoder, indices))
        up_signal = pitch_shift(signal, audio.SAMPLE_RATE, PITCH_UP_STEPS)
        down_signal = pitch_shift(signal, audio.SAMPLE_RATE, PITCH_DOWN_STEPS)
        up = heads.predict(_embed_signal(up_signal, encoder, indices))
        down = heads.predict(_embed_signal(down_signal, encoder, indices))

        for index, arousal, valence, state in clip_items:
            pos = positions[index]
            truth_a.append(arousal)
            pred_a.append(float(clean.arousal[pos]))
            truth_v.append(valence)
            pred_v.append(float(clean.valence[pos]))
            truth_s.append(state)
            pred_s.append(int(clean.state[pos]))
            pred_up.append(int(up.state[pos]))
            pred_down.append(int(down.state[pos]))
            language_groups.append(split[name]["language"])

    missing_states = sorted(set(range(N_STATES)) - set(truth_s))
    if missing_states:
        raise ValueError(
            "final-test UAR needs examples from all five states; "
            f"missing states: {missing_states}"
        )
    truth_array = np.asarray(truth_s)
    clean_array = np.asarray(pred_s)
    delta_up, flip_up = delta_uar_and_flip(
        truth_array, clean_array, np.asarray(pred_up)
    )
    delta_down, flip_down = delta_uar_and_flip(
        truth_array, clean_array, np.asarray(pred_down)
    )
    return {
        "arousal": {"truth": truth_a, "pred": pred_a},
        "valence": {"truth": truth_v, "pred": pred_v},
        "state": {"truth": truth_s, "pred": pred_s},
        "groups": {
            "language": {
                "truth": truth_s,
                "pred": pred_s,
                "group": language_groups,
            }
        },
        "attack": {
            "note": "real final-test predictions; pitch-shifted audio",
            "pitch_up_steps": PITCH_UP_STEPS,
            "pitch_down_steps": PITCH_DOWN_STEPS,
            "prosody_flattening": "not attempted",
            "content_swap": "not attempted",
            "delta_uar_pitch_up": round(delta_up, 4),
            "delta_uar_pitch_down": round(delta_down, 4),
            "flip_rate_pitch_up": round(flip_up, 4),
            "flip_rate_pitch_down": round(flip_down, 4),
        },
        "metadata": {
            "split": "final_test",
            "samples": len(truth_s),
            "train_split_sha256": sha256_file(train_split_path),
            "encoder_layers": layers,
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m eval.prepare_inputs")
    parser.add_argument(
        "--real",
        action="store_true",
        help="score the held-out final-test split (only after pipeline freeze)",
    )
    parser.add_argument(
        "--confirm-final-test",
        action="store_true",
        help="confirm the pipeline is frozen and final-test data is being opened once",
    )
    parser.add_argument(
        "--n",
        type=int,
        default=60,
        metavar="N",
        help="stub clips (default 60); ignored with --real",
    )
    parser.add_argument("--out", default=str(INPUTS_PATH), help="output path")
    parser.add_argument("--labels", default="data/labels/final_test.csv")
    parser.add_argument("--split", default="data/splits/final_test.csv")
    parser.add_argument("--train-split", default="data/splits/train.csv")
    parser.add_argument("--audio", default="data/raw")
    parser.add_argument("--heads", type=Path, default=HEADS_PATH)
    args = parser.parse_args(argv if argv is not None else sys.argv[1:])

    if args.real:
        if not args.confirm_final_test:
            print(
                "final-test scoring blocked: freeze the scoring pipeline first, "
                "then pass --confirm-final-test",
                file=sys.stderr,
            )
            return 2
        try:
            sections = build_real(
                labels_path=args.labels,
                split_path=args.split,
                audio_root=args.audio,
                heads_path=args.heads,
                train_split_path=args.train_split,
                confirm_final_test=True,
            )
            out = write_inputs(sections, Path(args.out))
        except (FileNotFoundError, ValueError, RuntimeError) as exc:
            print(f"final-test scoring stopped: {exc}", file=sys.stderr)
            return 2
        print(json.dumps({
            "out": str(out),
            "samples": sections["metadata"]["samples"],
            "mode": "real",
            "split": "final_test",
        }))
        return 0

    if args.confirm_final_test:
        print("--confirm-final-test requires --real", file=sys.stderr)
        return 2

    sections = build_stub(n=args.n)
    out = write_inputs(sections, Path(args.out))
    print(json.dumps({"out": str(out), "clips": args.n, "mode": "stub"}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
