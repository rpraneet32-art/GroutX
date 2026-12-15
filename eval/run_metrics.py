"""C6: the numbers for the results table (work unit 5.1).

Six numbers, each from the plan:
- CCC, for arousal and for valence.
- UAR, for the five states.
- WER, for the transcript.
- Fairness gap: the worst group UAR minus the best group UAR, per field.
- Latency p95, the time one update takes at the 95th percentile.
- Latch recall and precision.

CCC and UAR already live in ``groutx.calibrate``. This file imports them, so
the project has one implementation of each.

Every function works on plain arrays or lists. This file never reads audio and
never guesses a value: a missing input is reported as "not attempted".

    python -m eval.run_metrics --input eval/metrics_inputs.json

The input file is JSON:
    {
      "arousal":  {"truth": [...], "pred": [...]},
      "valence":  {"truth": [...], "pred": [...]},
      "state":    {"truth": [...], "pred": [...]},
      "wer":      [{"ref": "a text", "hyp": "a text"}],
      "latency_s": [0.012, 0.020],
      "latch":    {"truth": [false, true], "pred": [false, true]},
      "groups":   {"gender": {"truth": [...], "pred": [...]}}
    }
A section that is absent is printed as not attempted.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

from groutx.calibrate import ccc, uar

__all__ = [
    "ccc",
    "uar",
    "wer",
    "wer_total",
    "fairness_gap",
    "group_scores",
    "latency_p95",
    "latch_scores",
    "report",
    "main",
]

NOT_ATTEMPTED = "not attempted: no {name} data"

# A word is a letter or digit in any script, then more of the same. Devanagari
# letters and their marks (U+0900 to U+097F) count as letters, so a Hindi word
# stays one word. An apostrophe inside a word keeps it together: "don't".
WORD = re.compile(r"[^\W_][\w\u0900-\u097F]*(?:['\u2019][\w\u0900-\u097F]+)*")


def _words(text: str) -> list[str]:
    """Lower-case words, punctuation dropped, in any script. "Don't" stays one word."""
    return WORD.findall(str(text).casefold())


def _edits(ref: list[str], hyp: list[str]) -> int:
    """Word edits to turn `ref` into `hyp`: substitutions, inserts, deletes."""
    previous = list(range(len(hyp) + 1))
    for i, ref_word in enumerate(ref, 1):
        current = [i]
        for j, hyp_word in enumerate(hyp, 1):
            current.append(
                min(
                    previous[j] + 1,  # deletion
                    current[j - 1] + 1,  # insertion
                    previous[j - 1] + (ref_word != hyp_word),  # match or swap
                )
            )
        previous = current
    return previous[-1]


def wer(reference: str, hypothesis: str) -> float:
    """Word error rate for one utterance: edits / reference words.

    Text is compared as lower-case words, so case and punctuation do not count.
    An empty reference has no rate to give, so it raises ValueError.
    """
    ref = _words(reference)
    if not ref:
        raise ValueError("WER needs at least one reference word")
    return _edits(ref, _words(hypothesis)) / len(ref)


def wer_total(pairs: list[tuple[str, str]]) -> float:
    """Corpus WER: all edits over all reference words, not a mean of rates."""
    errors = 0
    total = 0
    for reference, hypothesis in pairs:
        ref = _words(reference)
        if not ref:
            raise ValueError("WER needs at least one reference word")
        errors += _edits(ref, _words(hypothesis))
        total += len(ref)
    if total == 0:
        raise ValueError("WER needs at least one reference word")
    return errors / total


def fairness_gap(scores: dict[str, float]) -> float:
    """Worst group score minus best group score, as a positive number.

    A gap of 0 means every group scores the same. One group gives 0: there is
    nothing to compare.
    """
    values = np.asarray(list(scores.values()), dtype=float)
    if values.size == 0:
        raise ValueError("fairness gap needs at least one group")
    if not np.isfinite(values).all():
        raise ValueError("fairness gap got a score that is not a number")
    if values.size == 1:
        return 0.0
    return float(values.max() - values.min())


def group_scores(
    y_true: list[int] | np.ndarray,
    y_pred: list[int] | np.ndarray,
    groups: list[str] | np.ndarray,
) -> dict[str, float]:
    """One UAR per group. Groups are the values of a supplied field.

    The three fields we report are gender, age band and language.
    """
    truth = np.asarray(y_true, dtype=int)
    pred = np.asarray(y_pred, dtype=int)
    labels = np.asarray(groups, dtype=str)
    if truth.size == 0 or truth.size != pred.size or truth.size != labels.size:
        raise ValueError("group scores need three lists of the same length")
    return {
        str(name): uar(truth[labels == name], pred[labels == name])
        for name in np.unique(labels)
    }


def latency_p95(samples: list[float] | np.ndarray) -> float:
    """The 95th percentile of update time, in seconds.

    95 of 100 updates finish faster than this number. It shows the stalls that
    an average hides.
    """
    values = np.asarray(samples, dtype=float)
    if values.size == 0:
        raise ValueError("latency p95 needs at least one sample")
    if not np.isfinite(values).all():
        raise ValueError("latency p95 got a time that is not a number")
    if (values < 0).any():
        raise ValueError("latency p95 got a negative time")
    return float(np.percentile(values, 95))


def latch_scores(
    truth: list[bool] | np.ndarray, pred: list[bool] | np.ndarray
) -> dict[str, float]:
    """Recall and precision of the 30 s latch. Latched seconds are positive.

    Recall: of the seconds that should latch, how many did.
    Precision: of the seconds that latched, how many should have.
    With no positive case, the score is 0.0, not a division by zero.
    """
    real = np.asarray(truth, dtype=bool).ravel()
    guess = np.asarray(pred, dtype=bool).ravel()
    if real.size == 0 or real.size != guess.size:
        raise ValueError("latch scores need two lists of the same length")
    hits = int(np.sum(real & guess))
    false_alarms = int(np.sum(~real & guess))
    missed = int(np.sum(real & ~guess))
    recall = hits / (hits + missed) if hits + missed else 0.0
    precision = hits / (hits + false_alarms) if hits + false_alarms else 0.0
    return {
        "recall": float(recall),
        "precision": float(precision),
        "hits": float(hits),
        "false_alarms": float(false_alarms),
        "missed": float(missed),
    }


def _pair(section: object, name: str) -> tuple[list[float], list[float]]:
    if not isinstance(section, dict):
        raise ValueError(f"{name} must be an object with truth and pred lists")
    if "truth" not in section or "pred" not in section:
        raise ValueError(f"{name} needs truth and pred lists")
    return list(section["truth"]), list(section["pred"])


def _group_column(section: dict, name: str) -> list[str]:
    """The field values that put each row in a group."""
    if "group" not in section:
        raise ValueError(f"{name} needs a group list for the fairness gap")
    return [str(value) for value in section["group"]]


def report(sections: dict) -> dict[str, float | str]:
    """Build the results row from the input sections.

    A missing section becomes "not attempted", never a zero.
    """
    if not isinstance(sections, dict):
        raise ValueError("metrics input must be a JSON object")
    table: dict[str, float | str] = {}

    for key, name in (("arousal", "ccc_arousal"), ("valence", "ccc_valence")):
        if key in sections:
            truth, pred = _pair(sections[key], key)
            table[name] = float(ccc(truth, pred))
        else:
            table[name] = NOT_ATTEMPTED.format(name=key)

    if "state" in sections:
        truth, pred = _pair(sections["state"], "state")
        table["uar_state"] = float(uar([int(x) for x in truth], [int(x) for x in pred]))
    else:
        table["uar_state"] = NOT_ATTEMPTED.format(name="state")

    if "wer" in sections:
        pairs = [(item["ref"], item["hyp"]) for item in sections["wer"]]
        table["wer"] = float(wer_total(pairs))
    else:
        table["wer"] = NOT_ATTEMPTED.format(name="transcript")

    if "latency_s" in sections:
        table["latency_p95_s"] = latency_p95(sections["latency_s"])
    else:
        table["latency_p95_s"] = NOT_ATTEMPTED.format(name="latency")

    if "latch" in sections:
        scores = latch_scores(sections["latch"]["truth"], sections["latch"]["pred"])
        table["latch_recall"] = scores["recall"]
        table["latch_precision"] = scores["precision"]
    else:
        table["latch_recall"] = NOT_ATTEMPTED.format(name="latch")
        table["latch_precision"] = NOT_ATTEMPTED.format(name="latch")

    groups = sections.get("groups", {})
    for field in ("gender", "age", "language"):
        if field not in groups:
            table[f"fairness_gap_{field}"] = NOT_ATTEMPTED.format(name=field)
            continue
        section = groups[field]
        truth, pred = _pair(section, field)
        table[f"fairness_gap_{field}"] = fairness_gap(
            group_scores(
                [int(x) for x in truth],
                [int(x) for x in pred],
                _group_column(section, field),
            )
        )

    if "attack" in sections:
        attack = sections["attack"]
        try:
            delta_up = float(attack["delta_uar_pitch_up"])
            delta_down = float(attack["delta_uar_pitch_down"])
            flip_up = float(attack["flip_rate_pitch_up"])
            flip_down = float(attack["flip_rate_pitch_down"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"attack section is malformed: {exc}") from exc
        table["delta_uar"] = round(max(delta_up, delta_down), 4)
        table["flip_rate"] = round(max(flip_up, flip_down), 4)
    else:
        table["delta_uar"] = NOT_ATTEMPTED.format(name="attack")
        table["flip_rate"] = NOT_ATTEMPTED.format(name="attack")

    return table


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Print CCC, UAR, WER, fairness gap, p95 and latch scores."
    )
    parser.add_argument("--input", default="eval/metrics_inputs.json")
    parser.add_argument("--json", default="", help="also write the table here")
    args = parser.parse_args(argv)

    path = Path(args.input)
    try:
        sections = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        print(
            f"metrics input missing: {path}\n"
            "Write the prediction arrays for the held-out split, then run again.",
            file=sys.stderr,
        )
        return 2
    except json.JSONDecodeError as exc:
        print(f"{path}: not JSON: {exc}", file=sys.stderr)
        return 2

    try:
        table = report(sections)
    except (KeyError, ValueError, TypeError) as exc:
        print(f"metrics stopped: {exc}", file=sys.stderr)
        return 2

    for name, value in table.items():
        shown = f"{value:.3f}" if isinstance(value, float) else value
        print(f"{name}: {shown}")
    if args.json:
        Path(args.json).write_text(json.dumps(table, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
