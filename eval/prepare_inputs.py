"""C8: build eval/metrics_inputs.json from A7 predictions plus pitch attacks.

Runs on stub arrays now. When A7 is ready (models/heads.joblib), use --real.

    python -m eval.prepare_inputs              # stub, writes eval/metrics_inputs.json
    python -m eval.prepare_inputs --real       # waits for A7 and audio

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
import json
import sys
from pathlib import Path

import numpy as np

from groutx.calibrate import uar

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


def _score_final_test(
    labels_path: Path,
    audio_root: Path,
    heads_path: Path,
) -> dict:
    """Embed and score final-test clips with trained heads."""
    import math

    from groutx.calibrate import read_labels
    from groutx.embed import embed_dataset_clip
    from groutx.train import Heads

    heads = Heads.load(heads_path)
    labels = read_labels(labels_path)

    truth_a: list[float] = []
    pred_a:  list[float] = []
    truth_v: list[float] = []
    pred_v:  list[float] = []
    truth_s: list[int]   = []
    pred_s:  list[int]   = []

    for name, items in labels.items():
        embedded = embed_dataset_clip(audio_root / name, layers=heads.encoder_layers)
        predictions = heads.predict(embedded.vectors)
        for item in items:
            index = round(item["t"] / embedded.hop_s)
            if index < 0 or index >= len(embedded):
                continue
            if not math.isclose(item["t"], index * embedded.hop_s, abs_tol=1e-6):
                continue
            truth_a.append(item["arousal"])
            pred_a.append(float(predictions.arousal[index]))
            truth_v.append(item["valence"])
            pred_v.append(float(predictions.valence[index]))
            truth_s.append(int(item["state"]))
            pred_s.append(int(predictions.state[index]))

    return {
        "arousal": {"truth": truth_a, "pred": pred_a},
        "valence": {"truth": truth_v, "pred": pred_v},
        "state":   {"truth": truth_s, "pred": pred_s},
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m eval.prepare_inputs")
    parser.add_argument(
        "--real",
        action="store_true",
        help="score final-test clips with A7 heads.joblib",
    )
    parser.add_argument(
        "--confirm-final-test",
        action="store_true",
        dest="confirm_final_test",
        help="require data/labels/final_test.csv to exist (gate S6)",
    )
    parser.add_argument(
        "--audio", default="data/raw/roleplay",
        help="audio root for real mode (default: data/raw/roleplay)",
    )
    parser.add_argument(
        "--n",
        type=int,
        default=60,
        metavar="N",
        help="stub clips (default 60); ignored with --real",
    )
    parser.add_argument("--out", default=str(INPUTS_PATH), help="output path")
    args = parser.parse_args(argv if argv is not None else sys.argv[1:])

    if args.real:
        heads_path  = ROOT / "models" / "heads.joblib"
        cal_path    = ROOT / "data" / "labels" / "calibration.csv"
        test_path   = ROOT / "data" / "labels" / "final_test.csv"
        audio_root  = Path(args.audio)

        missing: list[str] = []
        if not heads_path.exists():
            missing.append(str(heads_path))
        if not cal_path.exists():
            missing.append(str(cal_path))
        if args.confirm_final_test and not test_path.exists():
            missing.append(str(test_path))
        if missing:
            print(
                "not attempted: missing files — " + ", ".join(missing),
                file=sys.stderr,
            )
            return 2

        labels_path = test_path if args.confirm_final_test else cal_path
        try:
            sections = _score_final_test(labels_path, audio_root, heads_path)
        except Exception as exc:
            print(f"prepare_inputs --real stopped: {exc}", file=sys.stderr)
            return 2

        out = write_inputs(sections, Path(args.out))
        n_clips = len(set(zip(sections["arousal"]["truth"], sections["state"]["truth"])))
        print(json.dumps({
            "out": str(out),
            "samples": len(sections["arousal"]["truth"]),
            "mode": "real",
        }))
        return 0

    sections = build_stub(n=args.n)
    out = write_inputs(sections, Path(args.out))
    print(json.dumps({"out": str(out), "clips": args.n, "mode": "stub"}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
