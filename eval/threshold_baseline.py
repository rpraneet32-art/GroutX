"""C9 bonus baseline: the plain threshold (work unit 5.2, decision D4).

The obvious design, to show what GroutX adds over it:

    PROTECTED the moment d >= 0.72, with no margins, no SLOW DOWN in between
    and no latch. Otherwise NORMAL.

It reads the same event logs as ``eval.impact`` (each second records ``d``),
replays every call under this rule, and reports the same two Round 1 numbers,
so the two can sit side by side in results.md:

    threshold_handoff_recall@FAR   (and threshold_handoff_FAR)
    threshold_pretrigger_retreat_share

A call is "handed over" under the baseline when it ever reaches PROTECTED,
the same moment our agent transfers. The threshold is ``spec.D_SHARP``, so the
baseline uses our own number and only drops the margins, the middle light and
the latch.

    python -m eval.threshold_baseline --logs logs --labels data/labels/roleplay_labels.csv
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from eval import impact
from eval.impact import Call
from groutx import spec

__all__ = ["threshold_bands", "as_baseline", "report", "main"]


def threshold_bands(d: list[float], threshold: float = spec.D_SHARP) -> list[str]:
    """The plain rule, second by second."""
    return ["PROTECTED" if value >= threshold else "NORMAL" for value in d]


def as_baseline(call: Call) -> Call:
    """The same call, with the light the plain threshold would have shown."""
    bands = threshold_bands(call.d)
    return Call(
        name=call.name,
        bands=bands,
        rho_q=list(call.rho_q),
        d=list(call.d),
        handed_over="PROTECTED" in bands,
    )


def report(calls: list[Call], labels: dict[str, dict[str, str]]) -> dict[str, object]:
    used = [as_baseline(c) for c in calls if c.scored and c.d and c.name in labels]
    needs_human = [labels[c.name]["needs_human"].strip().lower() == "yes" for c in used]
    recall, far = impact.handoff_recall_far(used, needs_human)
    return {
        "threshold_handoff_recall@FAR": recall,
        "threshold_handoff_FAR": far,
        "threshold_pretrigger_retreat_share": impact.pretrigger_retreat_share(used),
        "threshold_n_calls_used": len(used),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Print the plain-threshold baseline rows (C9 bonus).")
    parser.add_argument("--logs", default="logs")
    parser.add_argument("--labels", default="data/labels/roleplay_labels.csv")
    parser.add_argument("--json", default="")
    args = parser.parse_args(argv)

    if not Path(args.logs).is_dir():
        print(f"no log folder: {args.logs}\nReplay the labelled calls first.", file=sys.stderr)
        return 2
    try:
        labels = impact.read_labels(args.labels)
    except FileNotFoundError:
        print(f"labels missing: {args.labels}", file=sys.stderr)
        return 2

    table = report(impact.read_calls(args.logs), labels)
    for name, value in table.items():
        shown = f"{value:.3f}" if isinstance(value, float) else value
        print(f"{name}: {shown}")
    if args.json:
        Path(args.json).write_text(json.dumps(table, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
