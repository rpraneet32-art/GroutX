"""C12: one command rebuilds report/results.md from scratch (check E5).

    python -m eval.make_table

It runs every number in-process from the saved inputs, so nothing is copied by
hand and nothing is invented:

    Expected impact   from the call event logs (logs/), the labels and E1  (eval.impact)
    Extra measures    from the same logs                                    (eval.impact)
    Model metrics     from eval/metrics_inputs.json                         (eval.run_metrics)
                      and the two label sheets for alpha                    (groutx.agreement)
    Baselines         from the same logs                                    (eval.threshold_baseline)

Every row has four columns: metric, value, data used, command. A value is a
number or "not attempted: reason"; anything else stops the build. On a fresh
clone the logs and the metrics input do not exist yet, so those rows say so.

The page has no date or time in it, so two builds from the same inputs give
the same file, and a changed file means a changed number.

To add a row later (for example C8's delta_uar or C9's eGeMAPS UAR): make the
tool return it under the key named in ROWS below, and it fills in by itself.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path

from eval import impact, run_metrics, threshold_baseline
from groutx import agreement

__all__ = ["Row", "build", "render", "main"]

LOGS = Path("logs")
LABELS = Path("data/labels/roleplay_labels.csv")
E1 = Path("report/runs/E1.txt")
METRICS_INPUT = Path("eval/metrics_inputs.json")
SPLITS = Path("data/splits")
OUT = Path("report/results.md")

CMD_IMPACT = "python -m eval.impact --logs logs --labels data/labels/roleplay_labels.csv"
CMD_E1 = "pytest tests/test_gate.py tests/test_fuzz.py --rows stub -q -s"
CMD_METRICS = "python -m eval.run_metrics --input eval/metrics_inputs.json"
CMD_ALPHA = "python -m groutx.agreement"
CMD_BASELINE = "python -m eval.threshold_baseline --logs logs --labels data/labels/roleplay_labels.csv"
CMD_ATTACKS = "not built yet (C8)"
CMD_BASELINES = "python -m eval.baselines (not built yet, C9)"

NO_LOGS = "not attempted: no call event logs in logs/ (replay the labelled clips first)"
NO_METRICS = "not attempted: no eval/metrics_inputs.json (waits for A7 predictions and C7 transcripts)"

SECTIONS = ("Expected impact", "Extra measures", "Model metrics", "Baselines")


@dataclass(frozen=True)
class Row:
    section: str
    metric: str
    value: object
    data: str
    command: str


# The order of the page. (section, metric shown, source, key in that source's output)
ROWS = [
    ("Expected impact", "prohibited_after_latch", "impact", "prohibited_after_latch"),
    ("Expected impact", "handoff_recall@FAR", "impact", "handoff_recall@FAR"),
    ("Expected impact", "handoff_FAR", "impact", "handoff_FAR"),
    ("Expected impact", "pretrigger_retreat_share", "impact", "pretrigger_retreat_share"),
    ("Extra measures", "false_alarm_cost", "impact", "false_alarm_cost"),
    ("Extra measures", "false_alarm_cost_from_audio", "impact", "false_alarm_cost_from_audio"),
    ("Extra measures", "r_auroc", "impact", "r_auroc"),
    ("Model metrics", "ccc_arousal", "metrics", "ccc_arousal"),
    ("Model metrics", "ccc_valence", "metrics", "ccc_valence"),
    ("Model metrics", "uar_state", "metrics", "uar_state"),
    ("Model metrics", "wer", "metrics", "wer"),
    ("Model metrics", "delta_uar", "metrics", "delta_uar"),
    ("Model metrics", "flip_rate", "metrics", "flip_rate"),
    ("Model metrics", "fairness_gap_gender", "metrics", "fairness_gap_gender"),
    ("Model metrics", "fairness_gap_age", "metrics", "fairness_gap_age"),
    ("Model metrics", "fairness_gap_language", "metrics", "fairness_gap_language"),
    ("Model metrics", "latency_p95_s", "metrics", "latency_p95_s"),
    ("Model metrics", "latch_recall", "metrics", "latch_recall"),
    ("Model metrics", "latch_precision", "metrics", "latch_precision"),
    ("Model metrics", "krippendorff_alpha", "alpha", "alpha"),
    ("Baselines", "threshold_handoff_recall@FAR", "baseline", "threshold_handoff_recall@FAR"),
    ("Baselines", "threshold_handoff_FAR", "baseline", "threshold_handoff_FAR"),
    ("Baselines", "threshold_pretrigger_retreat_share", "baseline", "threshold_pretrigger_retreat_share"),
    ("Baselines", "egemaps_uar_state", "baselines", "egemaps_uar_state"),
    ("Baselines", "egemaps_ccc_arousal", "baselines", "egemaps_ccc_arousal"),
    ("Baselines", "text_only_uar_state", "baselines", "text_only_uar_state"),
]

# Rows whose tool does not exist yet. The reason is printed instead of a number.
NOT_BUILT = {
    "delta_uar": "not attempted: the content-swap and prosody attack run is not built yet (C8)",
    "flip_rate": "not attempted: the content-swap and prosody attack run is not built yet (C8)",
    "egemaps_uar_state": "not attempted: the eGeMAPS baseline is not built yet (C9)",
    "egemaps_ccc_arousal": "not attempted: the eGeMAPS baseline is not built yet (C9)",
    "text_only_uar_state": "not attempted: the text-only baseline is not built yet (C9)",
}


# --- 1. Where each number came from -------------------------------------------


def _piles(splits: Path) -> dict[str, str]:
    """File name -> pile, from the frozen split files."""
    piles: dict[str, str] = {}
    for path in sorted(Path(splits).glob("*.csv")):
        with path.open(encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                piles[row["file_name"]] = row["pile"]
    return piles


def _calls_used(calls: list[impact.Call], labels: dict, piles: dict[str, str]) -> str:
    """'calibration 32 + final_test 30 role-play calls'."""
    counts: dict[str, int] = {}
    for call in calls:
        if call.scored and call.name in labels:
            pile = piles.get(call.name, "no pile")
            counts[pile] = counts.get(pile, 0) + 1
    if not counts:
        return "no labelled call logs"
    return " + ".join(f"{pile} {n}" for pile, n in sorted(counts.items())) + " role-play calls"


def _e1_data(e1: Path) -> str:
    try:
        match = re.search(r"over (\d+) decisions", Path(e1).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return "no E1 run saved"
    return f"{match.group(1)} gate decisions, 240 fuzz calls on stub rows (E1)" if match else "E1 run"


def _metric_counts(sections: dict) -> dict[str, str]:
    """How many items each model metric was measured on."""
    def n_truth(key: str) -> int:
        return len(sections[key]["truth"])

    counts: dict[str, str] = {}
    for key, rows in (("arousal", "ccc_arousal"), ("valence", "ccc_valence"), ("state", "uar_state")):
        if key in sections:
            counts[rows] = f"{n_truth(key)} windows"
    if "wer" in sections:
        counts["wer"] = f"{len(sections['wer'])} transcript pairs"
    if "latency_s" in sections:
        counts["latency_p95_s"] = f"{len(sections['latency_s'])} updates timed"
    if "latch" in sections:
        counts["latch_recall"] = counts["latch_precision"] = f"{len(sections['latch']['truth'])} calls"
    for field in ("gender", "age", "language"):
        if field in sections.get("groups", {}):
            counts[f"fairness_gap_{field}"] = f"{len(sections['groups'][field]['truth'])} windows"
    return counts


# --- 2. Building the rows ------------------------------------------------------


def build(
    logs: Path = LOGS,
    labels: Path = LABELS,
    e1: Path = E1,
    metrics_input: Path = METRICS_INPUT,
    splits: Path = SPLITS,
    sheet_a: Path = agreement.SHEET_A,
    sheet_b: Path = agreement.SHEET_B,
) -> list[Row]:
    """Every row of results.md, in page order."""
    labels_by_file = impact.read_labels(labels)
    calls = impact.read_calls(logs) if Path(logs).is_dir() else []
    has_logs = any(c.scored for c in calls)
    log_data = _calls_used(calls, labels_by_file, _piles(splits)) if has_logs else "none yet"

    out: dict[str, dict] = {}
    data: dict[str, dict] = {}

    # Expected impact and extra measures
    out["impact"] = impact.report(calls, labels_by_file, e1)
    data["impact"] = {k: log_data for k in out["impact"]}
    data["impact"]["prohibited_after_latch"] = _e1_data(e1)
    if not has_logs:
        out["impact"] = {k: (v if k == "prohibited_after_latch" else NO_LOGS) for k, v in out["impact"].items()}

    # Model metrics
    if Path(metrics_input).is_file():
        sections = json.loads(Path(metrics_input).read_text(encoding="utf-8"))
        out["metrics"] = run_metrics.report(sections)
        data["metrics"] = _metric_counts(sections)
    else:
        out["metrics"] = {k: NO_METRICS for k in run_metrics.report({})}
        data["metrics"] = {}

    # Agreement between the two labellers
    agree = agreement.compare(sheet_a, sheet_b)
    out["alpha"] = {"alpha": agree["alpha"] if agree["status"] == "measured" else agree["status"]}
    data["alpha"] = {"alpha": f"role-play segments: sheet A {agree['segments_a']}, sheet B {agree['segments_b']}"}

    # Baselines
    out["baseline"] = threshold_baseline.report(calls, labels_by_file)
    data["baseline"] = {k: log_data for k in out["baseline"]}
    if not has_logs:
        out["baseline"] = {k: NO_LOGS for k in out["baseline"]}
    out["baselines"], data["baselines"] = {}, {}

    commands = {
        "impact": CMD_IMPACT,
        "metrics": CMD_METRICS,
        "alpha": CMD_ALPHA,
        "baseline": CMD_BASELINE,
        "baselines": CMD_BASELINES,
    }
    rows = []
    for section, metric, source, key in ROWS:
        value = out[source].get(key, NOT_BUILT.get(key, f"not attempted: {source} gave no {key}"))
        command = commands[source]
        if key == "prohibited_after_latch":
            command = CMD_E1
        elif key in ("delta_uar", "flip_rate") and key not in out[source]:
            command = CMD_ATTACKS
        rows.append(Row(section, metric, value, data[source].get(key, "none yet"), command))
    for row in rows:
        _check(row)
    return rows


def _check(row: Row) -> None:
    """A value is a finite number or 'not attempted: reason'. Nothing else."""
    value = row.value
    if isinstance(value, bool):
        raise ValueError(f"{row.metric}: a yes/no is not a result")
    if isinstance(value, (int, float)):
        if not math.isfinite(value):
            raise ValueError(f"{row.metric}: {value} is not a number")
        return
    if isinstance(value, str) and value.startswith("not attempted"):
        return
    raise ValueError(f"{row.metric}: {value!r} is neither a number nor 'not attempted: reason'")


# --- 3. The page ----------------------------------------------------------------


def _shown(value: object) -> str:
    if isinstance(value, float):
        return f"{value:.3f}"
    return str(value)


def _cell(text: str) -> str:
    return text.replace("|", "\\|")


def render(rows: list[Row]) -> str:
    lines = [
        "# GroutX results",
        "",
        "Rebuilt by `python -m eval.make_table` (check E5). Do not edit by hand: "
        "change the inputs and run it again.",
        "",
        "Every value is a number or \"not attempted: reason\". "
        "The definitions of the impact rows are in `eval/impact.py`, word for word from the plan.",
    ]
    for section in SECTIONS:
        lines += ["", f"## {section}", "", "| metric | value | data used | command |", "|---|---|---|---|"]
        for row in rows:
            if row.section == section:
                lines.append(
                    f"| {_cell(row.metric)} | {_cell(_shown(row.value))} | "
                    f"{_cell(row.data)} | `{_cell(row.command)}` |"
                )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Rebuild report/results.md (check E5).")
    parser.add_argument("--out", default=str(OUT))
    parser.add_argument("--logs", default=str(LOGS))
    parser.add_argument("--metrics-input", default=str(METRICS_INPUT))
    args = parser.parse_args(argv)

    try:
        rows = build(logs=Path(args.logs), metrics_input=Path(args.metrics_input))
    except (FileNotFoundError, KeyError, ValueError) as exc:
        print(f"results table stopped: {exc}", file=sys.stderr)
        return 2
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render(rows), encoding="utf-8")
    numbers = sum(isinstance(r.value, (int, float)) for r in rows)
    print(f"wrote {out}: {len(rows)} rows, {numbers} numbers, {len(rows) - numbers} not attempted")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
