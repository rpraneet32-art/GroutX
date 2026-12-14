"""C11: the Expected-impact numbers (work unit 5.4).

Reads the event logs that ``groutx.simulate`` writes (one ``logs/<call>.jsonl``
per call) and the role-play labels, and gives the rows for ``results.md``:

    prohibited_after_latch     Round 1 promise   (B7, read from report/runs/E1.txt)
    handoff_recall@FAR         Round 1 promise   (two numbers: recall and FAR)
    pretrigger_retreat_share   Round 1 promise
    false_alarm_cost           extra measure     (two numbers: held share, audio share)
    r_auroc                    extra measure

The definitions, word for word from the plan, so nobody can say we chose a
flattering one:

* pretrigger_retreat_share: among calls that reached PROTECTED, the share where
  the light was SLOW DOWN for at least 1 second before PROTECTED first fired.
* handoff_recall@FAR: recall: of calls labelled needs_human = yes, the share
  handed to a human. FAR (false-alarm rate): of calls labelled no, the share
  handed over anyway. Both are printed.
* false_alarm_cost: on calls labelled needs_human = no, the share of seconds the
  agent was held back (SLOW DOWN or PROTECTED), and how much of that came from
  poor audio (rho_Q < 0).
* r_auroc: how well r separates kept promises from the rest:
  roc_auc_score(kept, mean r per call).

"Handed to a human" means the call log has a ``handoff_start`` event. A call is
matched to its label by the audio file name in its ``consent`` event. A call
with no scored second (no consent) has no light, so it is left out and counted.

Every number is a value or "not attempted: reason". A group smaller than
``MIN_N`` calls is "not attempted at n = k", never a number from three calls.

    python -m eval.impact --logs logs --labels data/labels/roleplay_labels.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

from sklearn.metrics import roc_auc_score

__all__ = [
    "Call",
    "read_call",
    "read_calls",
    "read_labels",
    "pretrigger_retreat_share",
    "handoff_recall_far",
    "false_alarm_cost",
    "r_auroc",
    "prohibited_after_latch",
    "report",
    "main",
]

MIN_N = 5  # smallest group that gets a number
HELD = {"SLOW DOWN", "PROTECTED"}
E1_LINE = re.compile(r"prohibited_after_latch = (\d+) over (\d+) decisions")


@dataclass
class Call:
    """One replayed call, as its event log tells it."""

    name: str  # the audio file name, the key into the labels
    bands: list[str] = field(default_factory=list)  # one light per second
    rho_q: list[float | None] = field(default_factory=list)
    d: list[float] = field(default_factory=list)  # distress score per second
    r: list[float] = field(default_factory=list)  # empty if the log has no r
    handed_over: bool = False

    @property
    def scored(self) -> bool:
        return bool(self.bands)


# --- 1. Reading the logs and the labels -----------------------------------


def read_call(path: str | Path) -> Call:
    """One ``.jsonl`` event log into a Call."""
    call = Call(name="")
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        event = json.loads(line)
        kind = event.get("event")
        if kind == "consent":
            call.name = Path(str(event.get("audio", ""))).name
        elif kind == "second" and "band" in event:
            call.bands.append(event["band"])
            call.rho_q.append(event.get("rho_Q"))
            if isinstance(event.get("d"), (int, float)):
                call.d.append(float(event["d"]))
            if isinstance(event.get("r"), (int, float)):
                call.r.append(float(event["r"]))
        elif kind == "handoff_start":
            call.handed_over = True
    return call


def read_calls(folder: str | Path) -> list[Call]:
    return [read_call(p) for p in sorted(Path(folder).glob("*.jsonl"))]


def read_labels(path: str | Path) -> dict[str, dict[str, str]]:
    """The role-play label sheet, keyed by file name."""
    with Path(path).open(encoding="utf-8", newline="") as f:
        return {row["file"]: row for row in csv.DictReader(f)}


def _too_small(n: int) -> str:
    return f"not attempted at n = {n}"


# --- 2. The four impact numbers --------------------------------------------


def pretrigger_retreat_share(calls: list[Call]) -> float | str:
    """Among calls that reached PROTECTED, the share with SLOW DOWN before it."""
    reached = [c for c in calls if "PROTECTED" in c.bands]
    if len(reached) < MIN_N:
        return _too_small(len(reached))
    retreated = sum("SLOW DOWN" in c.bands[: c.bands.index("PROTECTED")] for c in reached)
    return retreated / len(reached)


def handoff_recall_far(calls: list[Call], needs_human: list[bool]) -> tuple[float | str, float | str]:
    """(recall on needs_human = yes, false-alarm rate on needs_human = no)."""
    yes = [c for c, need in zip(calls, needs_human) if need]
    no = [c for c, need in zip(calls, needs_human) if not need]
    recall = sum(c.handed_over for c in yes) / len(yes) if len(yes) >= MIN_N else _too_small(len(yes))
    far = sum(c.handed_over for c in no) / len(no) if len(no) >= MIN_N else _too_small(len(no))
    return recall, far


def false_alarm_cost(calls: list[Call], needs_human: list[bool]) -> tuple[float | str, float | str]:
    """On calls that did not need a human: (share of seconds held back,
    share of those held seconds where rho_Q < 0, i.e. caused by poor audio)."""
    no = [c for c, need in zip(calls, needs_human) if not need]
    if len(no) < MIN_N:
        return _too_small(len(no)), _too_small(len(no))
    seconds = sum(len(c.bands) for c in no)
    held = [(band, q) for c in no for band, q in zip(c.bands, c.rho_q) if band in HELD]
    held_share = len(held) / seconds if seconds else 0.0
    if not held:
        return held_share, "not attempted: no held seconds"
    from_audio = sum(q is not None and q < 0 for _, q in held)
    return held_share, from_audio / len(held)


def r_auroc(calls: list[Call], kept: list[bool]) -> float | str:
    """How well mean r per call separates kept promises from the rest."""
    pairs = [(k, sum(c.r) / len(c.r)) for c, k in zip(calls, kept) if c.r]
    if not pairs:
        return "not attempted: the event log has no r"
    n_kept = sum(k for k, _ in pairs)
    n_rest = len(pairs) - n_kept
    if min(n_kept, n_rest) < MIN_N:
        return _too_small(min(n_kept, n_rest))
    return float(roc_auc_score([k for k, _ in pairs], [r for _, r in pairs]))


def prohibited_after_latch(e1_path: str | Path) -> int | str:
    """B7's number, read from the saved E1 run (report/runs/E1.txt)."""
    try:
        text = Path(e1_path).read_text(encoding="utf-8")
    except FileNotFoundError:
        return f"not attempted: no E1 output at {e1_path}"
    match = E1_LINE.search(text)
    if not match:
        return f"not attempted: no prohibited_after_latch line in {e1_path}"
    return int(match.group(1))


# --- 3. The rows -------------------------------------------------------------


def report(calls: list[Call], labels: dict[str, dict[str, str]], e1_path: str | Path) -> dict[str, object]:
    """All impact rows, plus how many calls each part used."""
    scored = [c for c in calls if c.scored]
    used = [c for c in scored if c.name in labels]
    needs_human = [labels[c.name]["needs_human"].strip().lower() == "yes" for c in used]
    kept = [labels[c.name]["outcome"].strip().lower() == "kept" for c in used]

    recall, far = handoff_recall_far(used, needs_human)
    held, from_audio = false_alarm_cost(used, needs_human)
    return {
        "prohibited_after_latch": prohibited_after_latch(e1_path),
        "handoff_recall@FAR": recall,
        "handoff_FAR": far,
        "pretrigger_retreat_share": pretrigger_retreat_share(used),
        "false_alarm_cost": held,
        "false_alarm_cost_from_audio": from_audio,
        "r_auroc": r_auroc(used, kept),
        "n_calls_used": len(used),
        "n_calls_needs_human": sum(needs_human),
        "n_calls_not_scored": len(calls) - len(scored),
        "n_calls_unlabelled": len(scored) - len(used),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Print the Expected-impact rows (C11).")
    parser.add_argument("--logs", default="logs", help="folder of <call>.jsonl event logs")
    parser.add_argument("--labels", default="data/labels/roleplay_labels.csv")
    parser.add_argument("--e1", default="report/runs/E1.txt")
    parser.add_argument("--json", default="", help="also write the rows here")
    args = parser.parse_args(argv)

    if not Path(args.logs).is_dir():
        print(f"no log folder: {args.logs}\nReplay the labelled calls first.", file=sys.stderr)
        return 2
    try:
        labels = read_labels(args.labels)
    except FileNotFoundError:
        print(f"labels missing: {args.labels}", file=sys.stderr)
        return 2

    table = report(read_calls(args.logs), labels, args.e1)
    for name, value in table.items():
        shown = f"{value:.3f}" if isinstance(value, float) else value
        print(f"{name}: {shown}")
    if args.json:
        Path(args.json).write_text(json.dumps(table, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
