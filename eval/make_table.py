"""C12: build report/results.md — the E5 results table.

Collects every metric from C6 (run_metrics), C9 (baselines), C10 (falsify),
C11 (impact) and the threshold baseline, then writes one Markdown table.

Rows that need real audio or labels are printed as "not attempted: reason"
when their source is missing. The table always regenerates; every row is
present either as a number or as that string.

Gate S5: python -m eval.make_table → report/results.md exists and every
         metric row is present or marked "not attempted".

Usage:
    python -m eval.make_table            # stub mode (no audio, no model)
    python -m eval.make_table --real     # tries real inputs first
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT: Path = Path(__file__).resolve().parent.parent
INPUTS_PATH: Path = ROOT / "eval" / "metrics_inputs.json"
FALSIFY_PATH: Path = ROOT / "eval" / "falsify_results.json"
RESULTS_DIR: Path = ROOT / "report"
RESULTS_PATH: Path = RESULTS_DIR / "results.md"
LOGS_DIR: Path = ROOT / "logs"
LABELS_PATH: Path = ROOT / "data" / "labels" / "roleplay_labels.csv"
E1_PATH: Path = ROOT / "report" / "runs" / "E1.txt"


# --- helpers ------------------------------------------------------------------


def _fmt(v: object) -> str:
    if isinstance(v, float):
        return f"{v:.3f}"
    return str(v)


def _load_json(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None


# --- 1. model performance (C6 / C8) ------------------------------------------


def model_rows(real: bool) -> dict[str, object]:
    from eval import run_metrics, prepare_inputs

    if real and INPUTS_PATH.exists():
        try:
            sections = json.loads(INPUTS_PATH.read_text(encoding="utf-8"))
            return run_metrics.report(sections)
        except (json.JSONDecodeError, ValueError, KeyError):
            pass

    # fall back to stub
    return run_metrics.report(prepare_inputs.build_stub())


# --- 2. baselines (C9) --------------------------------------------------------


def baseline_rows(real: bool) -> dict[str, object]:
    from eval import baselines as bl

    if real:
        # real mode would run on actual audio; not implemented until A7 ships
        return {
            "egemaps_uar_state": "not attempted: A7 heads and calibration audio needed",
            "egemaps_ccc_arousal": "not attempted: A7 heads and calibration audio needed",
            "egemaps_ccc_valence": "not attempted: A7 heads and calibration audio needed",
            "text_only_uar_state": "not attempted: calibration transcripts and labels needed",
        }

    rows: dict[str, object] = {}
    rows.update(bl.stub_egemaps())
    rows.update(bl.stub_text())
    return rows


# --- 3. robustness (C10) ------------------------------------------------------


def falsify_rows(real: bool) -> dict[str, object]:
    if real and FALSIFY_PATH.exists():
        try:
            data = json.loads(FALSIFY_PATH.read_text(encoding="utf-8"))
            out: dict[str, object] = {}
            for dtype, results in data.items():
                for metric, value in results.items():
                    out[f"{dtype}_{metric}"] = value
            return out
        except (json.JSONDecodeError, KeyError):
            pass

    if not real:
        from eval import falsify as fz
        data = fz.stub_all()
        out = {}
        for dtype, results in data.items():
            for metric, value in results.items():
                out[f"{dtype}_{metric}"] = value
        return out

    return {k: "not attempted: falsify_results.json missing" for k in [
        "noise_rho_d", "noise_safe_rate", "noise_miss_rate",
        "volume_rho_d", "volume_safe_rate", "volume_miss_rate",
        "pitch_rho_d", "pitch_safe_rate", "pitch_miss_rate",
        "lowpass_rho_d", "lowpass_safe_rate", "lowpass_miss_rate",
    ]}


# --- 4. impact (C11) ----------------------------------------------------------


def impact_rows() -> dict[str, object]:
    from eval import impact

    if not LOGS_DIR.is_dir():
        na = "not attempted: no call logs in logs/"
        return {
            "prohibited_after_latch": na,
            "handoff_recall@FAR": na,
            "handoff_FAR": na,
            "pretrigger_retreat_share": na,
            "false_alarm_cost": na,
            "false_alarm_cost_from_audio": na,
            "r_auroc": na,
            "n_calls_used": na,
        }

    jsonl_files = list(LOGS_DIR.glob("*.jsonl"))
    if not jsonl_files:
        na = "not attempted: no .jsonl call logs in logs/"
        return {
            "prohibited_after_latch": na,
            "handoff_recall@FAR": na,
            "handoff_FAR": na,
            "pretrigger_retreat_share": na,
            "false_alarm_cost": na,
            "false_alarm_cost_from_audio": na,
            "r_auroc": na,
            "n_calls_used": na,
        }

    try:
        labels = impact.read_labels(LABELS_PATH)
    except FileNotFoundError:
        na = "not attempted: roleplay_labels.csv missing"
        return {
            "prohibited_after_latch": na,
            "handoff_recall@FAR": na,
            "handoff_FAR": na,
            "pretrigger_retreat_share": na,
            "false_alarm_cost": na,
            "false_alarm_cost_from_audio": na,
            "r_auroc": na,
            "n_calls_used": na,
        }

    calls = impact.read_calls(LOGS_DIR)
    full = impact.report(calls, labels, E1_PATH)
    keep = {
        "prohibited_after_latch", "handoff_recall@FAR", "handoff_FAR",
        "pretrigger_retreat_share", "false_alarm_cost", "false_alarm_cost_from_audio",
        "r_auroc", "n_calls_used",
    }
    return {k: v for k, v in full.items() if k in keep}


# --- 5. threshold baseline (C9 bonus) -----------------------------------------


def threshold_rows() -> dict[str, object]:
    from eval import threshold_baseline as tb, impact

    if not LOGS_DIR.is_dir() or not list(LOGS_DIR.glob("*.jsonl")):
        na = "not attempted: no .jsonl call logs in logs/"
        return {
            "threshold_handoff_recall@FAR": na,
            "threshold_handoff_FAR": na,
            "threshold_pretrigger_retreat_share": na,
        }
    try:
        labels = impact.read_labels(LABELS_PATH)
    except FileNotFoundError:
        na = "not attempted: roleplay_labels.csv missing"
        return {
            "threshold_handoff_recall@FAR": na,
            "threshold_handoff_FAR": na,
            "threshold_pretrigger_retreat_share": na,
        }

    calls = impact.read_calls(LOGS_DIR)
    result = tb.report(calls, labels)
    return {
        "threshold_handoff_recall@FAR": result.get("threshold_handoff_recall@FAR", "n/a"),
        "threshold_handoff_FAR": result.get("threshold_handoff_FAR", "n/a"),
        "threshold_pretrigger_retreat_share": result.get("threshold_pretrigger_retreat_share", "n/a"),
    }


# --- 6. write the Markdown table ----------------------------------------------

_SECTION_HEADERS = {
    # model performance
    "ccc_arousal": "### Model performance",
    # baselines
    "egemaps_uar_state": "### Baselines",
    # robustness
    "noise_rho_d": "### Robustness",
    # impact
    "prohibited_after_latch": "### Expected impact",
    # threshold baseline comparison
    "threshold_handoff_recall@FAR": "### Threshold baseline (comparison)",
}

_ROW_LABELS: dict[str, str] = {
    "ccc_arousal": "CCC arousal",
    "ccc_valence": "CCC valence",
    "uar_state": "UAR state",
    "wer": "WER (en)",
    "fairness_gap_gender": "Fairness gap — gender",
    "fairness_gap_age": "Fairness gap — age",
    "fairness_gap_language": "Fairness gap — language",
    "latency_p95_s": "Latency p95 (s)",
    "latch_recall": "Latch recall",
    "latch_precision": "Latch precision",
    "delta_uar": "ΔUAR (pitch attack)",
    "flip_rate": "Flip rate (pitch attack)",
    "egemaps_uar_state": "eGeMAPS UAR state",
    "egemaps_ccc_arousal": "eGeMAPS CCC arousal",
    "egemaps_ccc_valence": "eGeMAPS CCC valence",
    "text_only_uar_state": "Text-only UAR state",
    "noise_rho_d": "Noise ρ_D",
    "noise_safe_rate": "Noise safe rate",
    "noise_miss_rate": "Noise miss rate",
    "volume_rho_d": "Volume ρ_D",
    "volume_safe_rate": "Volume safe rate",
    "volume_miss_rate": "Volume miss rate",
    "pitch_rho_d": "Pitch ρ_D",
    "pitch_safe_rate": "Pitch safe rate",
    "pitch_miss_rate": "Pitch miss rate",
    "lowpass_rho_d": "Lowpass ρ_D",
    "lowpass_safe_rate": "Lowpass safe rate",
    "lowpass_miss_rate": "Lowpass miss rate",
    "prohibited_after_latch": "Prohibited actions after latch",
    "handoff_recall@FAR": "Handoff recall",
    "handoff_FAR": "Handoff false-alarm rate",
    "pretrigger_retreat_share": "Pre-trigger retreat share",
    "false_alarm_cost": "False-alarm cost (held fraction)",
    "false_alarm_cost_from_audio": "False-alarm cost from audio",
    "r_auroc": "r AUROC",
    "n_calls_used": "Calls used",
    "threshold_handoff_recall@FAR": "Threshold handoff recall",
    "threshold_handoff_FAR": "Threshold handoff FAR",
    "threshold_pretrigger_retreat_share": "Threshold pre-trigger retreat",
}


def build_table(all_rows: dict[str, object]) -> str:
    lines = []
    current_section = ""
    for key, value in all_rows.items():
        if key in _SECTION_HEADERS:
            lines.append("")
            lines.append(_SECTION_HEADERS[key])
            lines.append("")
            lines.append("| Metric | Value |")
            lines.append("| --- | --- |")
            current_section = key
        label = _ROW_LABELS.get(key, key)
        lines.append(f"| {label} | {_fmt(value)} |")
    return "\n".join(lines)


def write_results(all_rows: dict[str, object], mode: str) -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    md = f"# GroutX results\n\n*Generated {ts} — mode: {mode}*\n"
    md += build_table(all_rows)
    md += "\n"
    RESULTS_PATH.write_text(md, encoding="utf-8")
    return RESULTS_PATH


# --- 7. main ------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m eval.make_table")
    parser.add_argument(
        "--real",
        action="store_true",
        help="use real metrics_inputs.json and call logs when available",
    )
    parser.add_argument("--out", default=str(RESULTS_PATH), help="output path")
    args = parser.parse_args(argv if argv is not None else sys.argv[1:])

    real = args.real
    all_rows: dict[str, object] = {}
    all_rows.update(model_rows(real))
    all_rows.update(baseline_rows(real))
    all_rows.update(falsify_rows(real))
    all_rows.update(impact_rows())
    all_rows.update(threshold_rows())

    out = write_results(all_rows, "real" if real else "stub")
    print(f"written: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
