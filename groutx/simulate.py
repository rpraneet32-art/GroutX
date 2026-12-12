"""Replay harness (D4 + D5). Plays a recorded call through GroutX, one second at a time.

Check E2:  python -m groutx.simulate clips/calm.wav
Check E3:  python -m groutx.simulate clips/stressed.wav --speak
"""
import argparse
import math
import time
import uuid
from pathlib import Path

from groutx import gate
from groutx.dialogue import BYPASS, Agent, make_speaker
from groutx.schema import Band, row_problems
from groutx import tools

hhmmss = gate.hhmmss


def log_event(path, **fields):
    """B's shared event log (gate.log_event). No path means no log (used in tests)."""
    if path is not None:
        gate.log_event(path, **fields)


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


def format_line(rec):
    light = rec["band"]
    if rec.get("latched"):
        light += " (latched)"
    if rec.get("protection_unavailable"):
        light += " [protection unavailable: cannot hear clearly]"
    return (f"{hhmmss(rec['t'])} d={rec['d']:.2f} q={rec['q']:.2f} "
            f"rho_D={rec['rho_D']:+.2f} rho_Q={rec['rho_Q']:+.2f} {light}")


def format_turn(turn):
    pad = " " * 9
    if turn["bypass"]:
        return f"{pad}BYPASS -> {turn['action']} ({turn['reason']})"
    lines = []
    if turn["refused"]:
        lines.append(f"{pad}wants {turn['wanted']} -> {turn['refused']}")
    if turn["action"]:
        lines.append(f"{pad}does {turn['action']} -> {turn['reason']}")
    else:
        lines.append(f"{pad}stays silent: no allowed action")
    return "\n".join(lines)


def run(path, rows="stub", scenario=None, relative=False, realtime=False,
        events=None, log_dir="logs", call_id=None, out=print, source=None,
        speak=False, agent=None, opening=Band.NORMAL):
    """Replay one call. Returns one record per second (used by tests and the app)."""
    call_id = call_id or f"call_{uuid.uuid4().hex[:8]}"
    log_path = Path(log_dir) / f"{call_id}.jsonl" if log_dir else None
    records = []

    # Consent: demo files are CONFIRMED; --relative forces NO_SCORE (B8's consent.py later).
    consent = "NO_SCORE" if relative else "CONFIRMED"
    log_event(log_path, event="consent", state=consent, audio=str(path))
    if consent != "CONFIRMED":
        out("consent: NO_SCORE -> 0 rows scored, no collections content")
        return records

    source = source or get_source(rows, scenario)
    controller = gate.Controller(opening=opening)   # B's: monitor + six-cell table + latch

    # Every gate decision goes into the event log, with this second's rho_Q.
    now = {"rho_q": None}

    def logged_check(action, band, rho_d, t):
        return gate.check(action, band, rho_d, t, rho_q=now["rho_q"], log_path=log_path)

    agent = agent or Agent(gate=logged_check, tools=tools.make_tools(log_path))
    say = make_speaker(out) if speak else (lambda text: out(f'         AGENT: "{text}"'))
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
            light = controller.step(row)
        except StopIteration:
            break
        except Exception as e:
            crash = e
            break
        now["rho_q"] = light.rho_q

        turns = []
        for name in events.get(int(row.t), []):
            out(f"{hhmmss(row.t)} EVENT {name}")
            log_event(log_path, event="scripted", t=row.t, name=name)
            if name in BYPASS:
                turns.append(agent.bypass(row.t, name))

        rec = {"t": row.t, "d": row.d, "q": row.q,
               "rho_D": light.rho_d, "rho_Q": light.rho_q,
               "band": light.band.value, "latched": light.latched,
               "protection_unavailable": light.protection_unavailable,
               "cause": light.cause}
        records.append(rec)
        log_event(log_path, event="second", **rec)
        out(format_line(rec))

        turn = agent.step(row.t, light.band, light.rho_d)
        if turn:
            turns.append(turn)
        for turn in turns:
            out(format_turn(turn))
            if turn["line"]:
                say(turn["line"])
            log_event(log_path, event="turn", **turn)
        rec["turns"] = turns

        last_t = row.t
        if agent.ended:
            out(f"{hhmmss(row.t)} call ended")
            break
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
    p.add_argument("--speak", action="store_true", help="read agent lines aloud (pyttsx3)")
    p.add_argument("--log-dir", default="logs")
    a = p.parse_args(argv)
    run(a.path, rows=a.rows, scenario=a.scenario, relative=a.relative,
        realtime=a.realtime, events=load_events(a.events), log_dir=a.log_dir,
        speak=a.speak)


if __name__ == "__main__":
    main()