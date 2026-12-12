"""Replay harness (D4). Plays a recorded call through GroutX, one second at a time.

Check E2:  python -m groutx.simulate clips/calm.wav
"""
import argparse
import json
import math
import time
import uuid
from pathlib import Path

from groutx.bands import classify
from groutx.monitor import Monitor
from groutx.schema import Band, row_problems


def hhmmss(t):
    t = int(t)
    return f"{t // 3600:02d}:{t % 3600 // 60:02d}:{t % 60:02d}"


def log_event(path, **fields):
    """One JSON line per event. Switch to B's gate.log_event once B6 is merged."""
    if path is None:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(fields) + "\n")


def load_events(path):
    """Scripted moments, one per line: '45 ask_human'. Lines starting with # are ignored."""
    events = {}
    if not path:
        return events
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.split("#")[0].strip()
        if line:
            sec, name = line.split(maxsplit=1)
            events.setdefault(int(sec), []).append(name.strip())
    return events


def get_source(kind, scenario=None):
    if kind == "real":
        from groutx.heads import RealRows   # Person A, task A7
        return RealRows()
    from groutx.stub import StubRows
    return StubRows(scenario)


def has_nan(records):
    return any(isinstance(v, float) and math.isnan(v)
               for r in records for v in r.values())


def _num(x):
    return "  n/a" if x is None else f"{x:+.2f}"


def format_line(rec):
    light = rec["band"] or "light n/a (B4/B5 not merged yet)"
    if rec.get("protection_unavailable"):
        light += " [protection unavailable: cannot hear clearly]"
    return (f"{hhmmss(rec['t'])} d={rec['d']:.2f} q={rec['q']:.2f} "
            f"rho_D={_num(rec['rho_D'])} rho_Q={_num(rec['rho_Q'])} {light}")


def run(path, rows="stub", scenario=None, relative=False, realtime=False,
        events=None, log_dir="logs", call_id=None, out=print, source=None):
    """Replay one call. Returns one record per second (used by tests and the app)."""
    call_id = call_id or f"call_{uuid.uuid4().hex[:8]}"
    log_path = Path(log_dir) / f"{call_id}.jsonl" if log_dir else None
    records = []

    # Consent: demo files are CONFIRMED; --relative forces NO_SCORE (B8 replaces this later).
    consent = "NO_SCORE" if relative else "CONFIRMED"
    log_event(log_path, event="consent", state=consent, audio=str(path))
    if consent != "CONFIRMED":
        out("consent: NO_SCORE -> 0 rows scored, no collections content")
        return records

    source = source or get_source(rows, scenario)
    monitor = Monitor()
    events = events or {}
    last_t = -1.0

    try:
        it = iter(source.rows_from_file(path))
    except Exception as e:
        it = iter(())
        crash = e
    else:
        crash = None

    while crash is None:
        try:
            row = next(it)
            problems = row_problems(row)
            if problems:
                raise ValueError("; ".join(problems))
        except StopIteration:
            break
        except Exception as e:
            crash = e
            break

        reading = monitor.update(row.d, row.q)
        rho_d, rho_q = reading.rho_d, reading.rho_q
        decision = classify(rho_d, rho_q)
        band, unavailable = decision.band, decision.protection_unavailable

        for name in events.get(int(row.t), []):
            out(f"{hhmmss(row.t)} EVENT {name}")
            log_event(log_path, event="scripted", t=row.t, name=name)

        rec = {"t": row.t, "d": row.d, "q": row.q, "rho_D": rho_d, "rho_Q": rho_q,
               "band": band.value if band else None,
               "protection_unavailable": unavailable}
        records.append(rec)
        log_event(log_path, event="second", **rec)
        out(format_line(rec))
        last_t = row.t
        if realtime:
            time.sleep(1)

    if crash is not None:
        # Fail safe: if the model breaks, no pressure for the rest of the call.
        t = last_t + 1
        out(f"{hhmmss(t)} ROW SOURCE FAILED ({crash}) -> SLOW DOWN for the rest of the call")
        rec = {"t": t, "band": Band.SLOW_DOWN.value, "error": str(crash)}
        records.append(rec)
        log_event(log_path, event="row_source_error", **rec)

    out(f"rows: {sum('d' in r for r in records)} | NaN: "
        f"{'YES' if has_nan(records) else 'no'} | log: {log_path}")
    return records


def main(argv=None):
    p = argparse.ArgumentParser(description="Replay a call through GroutX, one second at a time.")
    p.add_argument("path", help="audio file to replay")
    p.add_argument("--rows", choices=["stub", "real"], default="stub")
    p.add_argument("--scenario", help="stub only: calm, rising, spike, plateau, dead_line ...")
    p.add_argument("--realtime", action="store_true", help="wait 1 s per row")
    p.add_argument("--relative", action="store_true", help="someone else answered: score nothing")
    p.add_argument("--events", help="file of scripted moments, e.g. '45 ask_human'")
    p.add_argument("--log-dir", default="logs")
    a = p.parse_args(argv)
    run(a.path, rows=a.rows, scenario=a.scenario, relative=a.relative,
        realtime=a.realtime, events=load_events(a.events), log_dir=a.log_dir)


if __name__ == "__main__":
    main()