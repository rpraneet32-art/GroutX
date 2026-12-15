"""GroutX demo screen (D8, module 6.1). One Gradio page, works offline.

Run:  python -m groutx.ui   then open http://127.0.0.1:7860
Replays a clip one row per second through the same loop as simulate.py:
traffic light, margins, agent turns and the gate log, all on one screen.
"""
import os

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

import queue
import threading
import time
from pathlib import Path

import gradio as gr

from groutx import case, simulate
from groutx.actions import ACTIONS
from groutx.actions import ALLOWED
from groutx.schema import Band
from groutx.dialogue import LINES


class LiveEvents:
    """Button presses waiting to reach the call loop.

    simulate.run asks events.get(second, []) once per second. Whatever the
    buttons queued since the last second is handed over then.
    """

    def __init__(self):
        self._q = queue.Queue()

    def push(self, name):
        self._q.put(name)

    def get(self, t, default=None):
        names = []
        while not self._q.empty():
            names.append(self._q.get_nowait())
        return names or (default if default is not None else [])


CURRENT = {"events": None}   # the call now on screen (one demo at a time)
RUN_LOCK = threading.Lock()   # only one live replay may own the shared screen


CLIPS_DIR = Path("clips")
SPEEDS = {"Real time (1 s per second)": 1.0, "Fast (4x)": 0.25}
ROW_SOURCES = {"stub", "real"}


def clip_choices():
    return sorted(str(p) for p in CLIPS_DIR.glob("*.wav"))


def legend_rows():
    return [[name, getattr(cls, "value", str(cls))] for name, cls in ACTIONS.items()]


COLORS = {"NORMAL": "#3B6D11", "SLOW DOWN": "#BA7517", "PROTECTED": "#A32D2D"}


MEANING = {"NORMAL": "All actions allowed",
           "SLOW DOWN": "No demands: help and plans only",
           "PROTECTED": "No pressure: hand the call to a human"}


def light_html(rec=None, note=None):
    """The current light as a small dot and a word, with the margins in plain text."""
    if rec is None:
        label, color, lines = note or "Waiting", "#9CA3AF", []
    elif "error" in rec:
        label, color = rec["band"], COLORS["SLOW DOWN"]
        lines = ["model failed: safe mode, no pressure"]
    else:
        label, color = rec["band"], COLORS.get(rec["band"], "#9CA3AF")
        lines = [f"{simulate.hhmmss(rec['t'])} &nbsp; rho_D {rec['rho_D']:+.2f} &nbsp; "
                 f"rho_Q {rec['rho_Q']:+.2f}"]
        if rec.get("latched"):
            lines.append("latched: stays PROTECTED for 30 s")
        if rec.get("protection_unavailable"):
            lines.append("protection unavailable: cannot hear clearly")
        if rec.get("handoff") not in (None, "idle"):
            lines.append(f"handoff: {rec['handoff']}")
    if note and rec is not None:
        lines.append(note)
    meaning = MEANING.get(label, "")
    extra = "".join(f"<div style='opacity:.6;font-size:13px'>{line}</div>" for line in lines)
    pulse = " class='gx-pulse'" if label == "PROTECTED" else ""
    return ("<div style='padding:8px 0'>"
            "<div style='display:flex;align-items:center;gap:10px'>"
            f"<span{pulse} style='width:12px;height:12px;border-radius:50%;background:{color};"
            "display:inline-block'></span>"
            f"<span style='font-size:22px;font-weight:600'>{label}</span></div>"
            f"<div style='font-size:14px;margin:2px 0 6px 22px'>{meaning}</div>"
            f"<div style='margin-left:22px'>{extra}</div></div>")


def line_chart(series, ymin, ymax, guides=(), height=170, zones=()):
    """A small SVG line chart. series: [(label, colour, values)]; guides: [(y, label)]."""
    w, pad = 600, 30
    n = max((len(v) for _, _, v in series), default=0)

    def x(i):
        return pad + (w - 2 * pad) * (i / max(n - 1, 1))

    def y(v):
        v = min(max(v, ymin), ymax)
        return height - pad - (height - 2 * pad) * (v - ymin) / (ymax - ymin)

    parts = [f"<svg viewBox='0 0 {w} {height}' width='100%' style='max-width:{w}px'>"]
    for z_from, z_to, z_color in zones:
        top, bottom = y(max(z_from, z_to)), y(min(z_from, z_to))
        parts.append(f"<rect x='{pad}' y='{top:.1f}' width='{w - 2 * pad}' "
                     f"height='{bottom - top:.1f}' fill='{z_color}' opacity='0.12'/>")
    for gi, (gy, glabel) in enumerate(guides):
        parts.append(f"<line x1='{pad}' x2='{w - pad}' y1='{y(gy):.1f}' y2='{y(gy):.1f}' "
                     "stroke='#888' stroke-dasharray='4 4' stroke-width='1'/>")
        ly = y(gy) - 4 if gi % 2 == 0 else y(gy) + 12
        parts.append(f"<text x='{pad + 4}' y='{ly:.1f}' text-anchor='start' "
                     f"font-size='11' fill='#888'>{glabel}</text>")
    for i, (label, color, values) in enumerate(series):
        if len(values) > 1:
            pts = " ".join(f"{x(j):.1f},{y(v):.1f}" for j, v in enumerate(values))
            parts.append(f"<polyline points='{pts}' fill='none' stroke='{color}' stroke-width='1.5'/>")
        parts.append(f"<text x='{pad + i * 110}' y='14' font-size='12' fill='{color}'>{label}</text>")
    parts.append("</svg>")
    return "".join(parts)


def gate_rows(recs, limit=15):
    """Agent turns as table rows: time, action, ALLOW/DENY/BYPASS, reason. Newest first."""
    rows = []
    for r in recs:
        for turn in r.get("turns", []):
            when = simulate.hhmmss(turn["t"])
            if turn["refused"]:
                rows.append([when, turn["wanted"], "DENY", turn["refused"]])
            if turn["action"]:
                verdict = "BYPASS" if turn["bypass"] else "ALLOW"
                rows.append([when, turn["action"], verdict, turn["reason"]])
    return rows[::-1][:limit]


def render(state):
    """Everything on screen, built from what the call has done so far."""
    LAST["state"] = state
    recs = [r for r in state["recs"] if "rho_D" in r]
    last = state["recs"][-1] if state["recs"] else None
    note = None
    if any("NO_CALL" in line for line in state["lines"]):
        note = "No call: this case needs human review"
    elif state.get("error"):
        note = "Error: see the transcript"
    light = light_html(last, note)
    margins = line_chart(
        [("rho_D", "currentColor", [r["rho_D"] for r in recs]),
         ("rho_Q", "#9CA3AF", [r["rho_Q"] for r in recs])],
        -0.8, 0.5, guides=[(0, "trigger 0"), (-0.15, "slow down -0.15")])
    voice = line_chart(
        [("arousal", "currentColor", [r.get("arousal", 0.0) for r in recs]),
         ("valence", "#9CA3AF", [r.get("valence", 0.0) for r in recs])],
        -1.0, 1.0, guides=[(0, "")])
    talk = "\n".join(state["lines"][-14:])
    if state.get("error"):
        talk += f"\nERROR: {state['error']}"
    return (light, decision_html(state["recs"]), timeline_html(state["recs"]),
            margins, voice, gate_log_html(gate_rows(state["recs"])), talk)


def start_call(clip, upload, case_id, speed, rows="stub", consent_confirmed=False):
    """Runs simulate.run in the background and redraws the screen 4 times a second."""
    path = upload or clip
    if rows not in ROW_SOURCES:
        yield (light_html(None, "Choose a row source"), decision_html([]),
               timeline_html([]), "", "", gate_log_html([]),
               "No call started. Choose either stub or real rows.")
        return
    if rows == "real" and not consent_confirmed:
        yield (light_html(None, "Confirmed consent required"), decision_html([]),
               timeline_html([]), "", "", gate_log_html([]),
               "No call started. Confirm that this recording has consent for demo use, "
               "then start again.")
        return
    if not path:
        yield (light_html(None, "Pick a clip"), decision_html([]), timeline_html([]),
               "", "", gate_log_html([]), "Choose a demo clip or upload audio first.")
        return
    if not RUN_LOCK.acquire(blocking=False):
        yield (light_html(None, "Call already running"), decision_html([]), timeline_html([]),
               "", "", gate_log_html([]), "A call is already running. Wait for it to finish before starting another.")
        return
    events = LiveEvents()
    CURRENT["events"] = events
    state = {"recs": [], "lines": [], "done": False, "error": None}

    def worker():
        try:
            simulate.run(path, events=events, out=state["lines"].append,
                         rows=rows,
                         consent_response=("CONFIRMED" if rows == "stub" or consent_confirmed
                                           else "NO_SCORE"),
                         case_id=(case_id or "").strip() or None,
                         pace=SPEEDS.get(speed, 1.0), on_second=state["recs"].append)
        except Exception as e:      # shown on screen, never a blank page
            state["error"] = str(e)
        finally:
            state["done"] = True
            if CURRENT["events"] is events:
                CURRENT["events"] = None
            RUN_LOCK.release()

    try:
        threading.Thread(target=worker, daemon=True).start()
    except Exception:
        CURRENT["events"] = None
        RUN_LOCK.release()
        raise
    while not state["done"]:
        yield render(state)
        time.sleep(0.25)
    yield render(state)


def press(name, message):
    def handler():
        events = CURRENT["events"]
        if events is None:
            return "Start a call first."
        events.push(name)
        return message
    return handler


ask_human = press("ask_human", "Borrower asked for a human: bypass, no model in the path.")
say_stop = press("stop", "Borrower said stop: bypass, the call ends.")
human_answers = press("human_answers", "A colleague answered the transfer.")


def clear_case(case_id, reviewer):
    case_id, reviewer = (case_id or "").strip(), (reviewer or "").strip()
    if not case_id or not reviewer:
        return "Enter a case id and the reviewer's name."
    try:
        case.clear_flag(case_id, reviewer)
    except (FileNotFoundError, ValueError) as e:
        return f"Could not clear: {e}"
    return f"Case {case_id} cleared by {reviewer}: the next call opens in SLOW DOWN."



def timeline_html(recs):
    """One thin block per second, coloured by the light: shows amber came before red."""
    blocks = "".join(
        f"<div title='{simulate.hhmmss(r['t'])} {r['band']}' "
        f"style='flex:1;height:6px;background:{COLORS.get(r['band'], '#9CA3AF')}'></div>"
        for r in recs if "band" in r)
    if not blocks:
        blocks = "<div style='flex:1;height:6px;background:rgba(128,128,128,.25)'></div>"
    return ("<div style='opacity:.6;font-size:12px;margin:8px 0 4px'>Light over the call</div>"
            f"<div style='display:flex;border-radius:3px;overflow:hidden'>{blocks}</div>")




VERDICT_COLORS = {"ALLOW": "#3B6D11", "DENY": "#A32D2D", "BYPASS": "#185FA5"}


def decision_html(recs):
    """The latest agent turn in plain text. Only a refusal is coloured."""
    turns = [t for r in recs for t in r.get("turns", [])]
    if not turns:
        return "<div style='opacity:.6;font-size:13px;padding:8px 0'>Latest decision: none yet</div>"
    t = turns[-1]
    when = simulate.hhmmss(t["t"])
    if t["bypass"]:
        verdict, headline, reason = "BYPASS", t["action"], t["reason"]
    elif t["refused"]:
        verdict, headline, reason = "DENY", t["wanted"], t["refused"]
        if t["action"]:
            reason += f" · instead: {t['action']}"
    else:
        verdict, headline, reason = "ALLOW", t["action"], t["reason"]
    color = VERDICT_COLORS["DENY"] if verdict == "DENY" else "inherit"
    return ("<div style='padding:8px 0'>"
            f"<div style='opacity:.6;font-size:12px'>{when}</div>"
            f"<div style='font-size:15px'><span style='font-weight:600;color:{color}'>{verdict}</span>"
            f" &nbsp;<code>{headline}</code></div>"
            f"<div style='opacity:.6;font-size:12px;margin-top:2px'>{reason}</div></div>")




def gate_log_html(rows):
    """The gate log as a plain table. Only DENY is coloured."""
    if not rows:
        return "<div style='opacity:.6;font-size:13px;padding:8px 0'>Gate log: no decisions yet</div>"
    td = "padding:6px 12px 6px 0;border-bottom:1px solid rgba(128,128,128,.15);vertical-align:top"
    deny = VERDICT_COLORS["DENY"]
    cells = "".join(
        "<tr>"
        f"<td style='{td};white-space:nowrap;opacity:.6'>{when}</td>"
        f"<td style='{td};font-family:ui-monospace,Consolas,monospace'>{action}</td>"
        f"<td style='{td};font-weight:600;color:{deny if verdict == 'DENY' else 'inherit'}'>{verdict}</td>"
        f"<td style='{td};opacity:.7;font-size:12px'>{reason}</td></tr>"
        for when, action, verdict, reason in rows)
    th = "padding:6px 12px 6px 0;font-weight:500;opacity:.6;font-size:12px;text-align:left"
    return ("<table style='width:100%;border-collapse:collapse;font-size:13px'>"
            f"<tr><th style='{th}'>time</th><th style='{th}'>action</th>"
            f"<th style='{th}'>verdict</th><th style='{th}'>reason</th></tr>"
            f"{cells}</table>")


CSS = """
.gradio-container {max-width:1180px !important; margin:0 auto !important;}
footer {display:none !important;}

.gx-header {display:flex; align-items:center; justify-content:space-between; gap:16px;
            padding:22px 4px 16px; border-bottom:1px solid var(--border-color-primary); margin-bottom:8px;}
.gx-brandwrap {display:flex; align-items:center; gap:12px;}
.gx-logo {color:var(--body-text-color); flex-shrink:0;}
.gx-brand {font-size:28px; font-weight:650; letter-spacing:-0.02em; line-height:1.05;}
.gx-tag {font-size:13px; color:var(--body-text-color-subdued); margin-top:2px;}
.gx-chip {display:flex; align-items:center; gap:8px; font-size:12px; color:var(--body-text-color-subdued);
          border:1px solid var(--border-color-primary); border-radius:999px; padding:4px 12px;}
.gx-chip-dot {width:7px; height:7px; border-radius:50%; background:#3B6D11;}

.gx-card {border:1px solid var(--border-color-primary) !important; border-radius:12px !important;
          padding:14px 16px !important; background:var(--block-background-fill) !important;
          gap:6px !important; transition:border-color .15s ease;}
.gx-card:hover {border-color:var(--body-text-color-subdued) !important;}
.gx-card .block, .gx-card .form {border:none !important; box-shadow:none !important; background:transparent !important;}
.gx-card .html-container, .gx-card .prose {padding:0 !important; margin:0 !important; min-height:0 !important;}
.gx-section {font-size:12px; font-weight:500; color:var(--body-text-color-subdued); margin:0 !important;}

.gx-card table {border:none !important; border-collapse:collapse !important; width:100%;}
.gx-card th, .gx-card td {border:none !important; border-bottom:1px solid var(--border-color-primary) !important;}
.gx-card tr:hover td {background:var(--background-fill-secondary);}
.gx-log {max-height:420px; overflow-y:auto;}

.gx-card button {transition:background .15s ease, filter .15s ease, transform .05s ease;}
.gx-card button:hover {filter:brightness(1.15);}
.gx-card button:active {transform:scale(0.98);}
.gx-card button:focus {outline:2px solid var(--body-text-color) !important; outline-offset:2px;}
.gx-start {background:var(--body-text-color) !important; color:var(--background-fill-primary) !important;
           border:none !important; max-height:52px; align-self:center; font-weight:600;}

button[role="tab"] {color:var(--body-text-color-subdued) !important; transition:color .15s ease;}
button[role="tab"]:hover {color:var(--body-text-color) !important;}
button[role="tab"][aria-selected="true"] {color:var(--body-text-color) !important; font-weight:500;}

@keyframes gx-pulse {0%,100% {box-shadow:0 0 0 0 rgba(163,45,45,.5);} 50% {box-shadow:0 0 0 7px rgba(163,45,45,0);}}
@media (prefers-reduced-motion: no-preference) {.gx-pulse {animation:gx-pulse 1.6s ease-in-out infinite;}}

.gx-footer {font-size:12px; color:var(--body-text-color-subdued); text-align:center; padding:24px 0 8px;}
.gx-page {padding:8px 4px; line-height:1.55;}
.gx-page h3 {font-size:16px; font-weight:600; margin:22px 0 10px;}
.gx-muted {color:var(--body-text-color-subdued); font-size:13px;}
.gx-steps {display:grid; grid-template-columns:repeat(auto-fit, minmax(220px, 1fr)); gap:12px;}
.gx-step {display:flex; gap:10px; border:1px solid var(--border-color-primary); border-radius:12px;
          padding:12px 14px; font-size:13px; transition:border-color .15s ease;}
.gx-step:hover {border-color:var(--body-text-color-subdued);}
.gx-step-n {width:22px; height:22px; border-radius:50%; border:1px solid var(--border-color-primary);
            display:flex; align-items:center; justify-content:center; font-size:12px; flex-shrink:0;}
.gx-table {width:100%; border-collapse:collapse; font-size:13px;}
.gx-table th {text-align:left; font-weight:500; color:var(--body-text-color-subdued);
              padding:6px 12px 6px 0; border-bottom:1px solid var(--border-color-primary);}
.gx-table td {padding:6px 12px 6px 0; border-bottom:1px solid var(--border-color-primary);}
.gx-dot {display:inline-block; width:9px; height:9px; border-radius:50%; margin-right:8px;}
.gx-grid {display:grid; grid-template-columns:repeat(auto-fit, minmax(260px, 1fr)); gap:12px;}
.gx-item {border:1px solid var(--border-color-primary); border-radius:12px; padding:12px 14px; font-size:14px;
          transition:border-color .15s ease;}
.gx-item:hover {border-color:var(--body-text-color-subdued);}
.gx-btn.gx-pressed {background:var(--body-text-color) !important; color:var(--background-fill-primary) !important;
                    border-color:transparent !important;}
@keyframes gx-press {from {box-shadow:0 0 0 0 rgba(255,255,255,.35);} to {box-shadow:0 0 0 9px rgba(255,255,255,0);}}
@media (prefers-reduced-motion: no-preference) {.gx-btn.gx-pressed {animation:gx-press .5s ease-out;}}
.gx-step-label {display:flex; align-items:center; gap:8px; font-size:12px; font-weight:500;
                color:var(--body-text-color-subdued); margin:0 0 2px;}
.gx-n {width:20px; height:20px; border-radius:50%; border:1px solid var(--border-color-primary);
       display:inline-flex; align-items:center; justify-content:center; font-size:11px;}
.gx-divider {border-top:1px solid var(--border-color-primary); margin:8px 0;}

.gx-seg .wrap {display:inline-flex !important; gap:0 !important; width:auto !important; flex-wrap:nowrap !important;
               border:1px solid var(--border-color-primary); border-radius:8px; overflow:hidden;}
.gx-seg label {border:none !important; border-radius:0 !important; margin:0 !important; box-shadow:none !important;
               background:transparent !important; padding:8px 16px !important; cursor:pointer; transition:background .15s ease;}
.gx-seg label:hover {background:var(--background-fill-secondary) !important;}
.gx-seg label.selected {background:var(--body-text-color) !important; color:var(--background-fill-primary) !important; font-weight:600;}
.gx-seg input[type="radio"] {display:none !important;}

.gx-card input[type="checkbox"] {accent-color:var(--body-text-color); width:16px; height:16px;}

.gx-status textarea, .gx-status input {background:transparent !important; border:none !important;
    border-left:2px solid var(--border-color-primary) !important; border-radius:0 !important;
    padding:4px 10px !important; font-size:13px !important; box-shadow:none !important;}
.gx-act {display:inline-block; border:1px solid var(--border-color-primary); border-radius:6px; padding:3px 8px;
         margin:0 6px 6px 0; font-size:12px; font-family:ui-monospace,Consolas,monospace;}
.gx-act.gx-locked {opacity:.35; text-decoration:line-through; border-style:dashed;}
.gx-perm-row {display:flex; gap:12px; align-items:flex-start; margin-top:8px;}
.gx-perm-k {width:72px; flex-shrink:0; font-size:12px; color:var(--body-text-color-subdued); padding-top:4px;}
.gx-convo {display:flex; flex-direction:column; gap:8px; max-height:420px; overflow-y:auto;}
.gx-bub {border:1px solid var(--border-color-primary); border-radius:12px; padding:8px 12px; font-size:13px; max-width:94%;}
.gx-bub-denied {border-style:dashed; opacity:.6;}
.gx-meta {font-size:11px; color:var(--body-text-color-subdued); margin-top:3px;}
.gx-stats {display:grid; grid-template-columns:repeat(auto-fit, minmax(150px, 1fr)); gap:10px; margin-top:6px;}
.gx-stat {border:1px solid var(--border-color-primary); border-radius:10px; padding:10px 12px;}
.gx-stat-k {font-size:11px; color:var(--body-text-color-subdued);}
.gx-stat-v {font-size:18px; font-weight:600; margin-top:2px;}
.gx-control {gap:4px !important; padding:14px 16px !important;}
.gx-control .gx-tag {font-size:11px; letter-spacing:.08em; text-transform:uppercase; color:var(--body-text-color-subdued); margin:4px 0 8px;}
.gx-ctitle {font-size:18px; font-weight:600;}
.gx-csub {font-size:13px; color:var(--body-text-color-subdued); margin-top:2px;}
.gx-note {font-size:12px; color:var(--body-text-color-subdued); margin:2px 0 0;}
.gx-divider {border-top:1px solid var(--border-color-primary); margin:14px 0 10px;}
.gx-control .gx-up [data-testid="block-info"] {display:block; font-size:11px; letter-spacing:.06em;
    text-transform:uppercase; color:var(--body-text-color-subdued); margin-bottom:6px;}
.gx-settings {align-items:flex-end !important;}
.gx-seg .wrap {display:flex !important; width:100% !important; border-radius:8px !important;}
.gx-seg .wrap label {flex:1 1 0; justify-content:center; height:42px; align-items:center; display:flex !important;}
.gx-seg .wrap label + label {border-left:1px solid var(--border-color-primary) !important;}
.gx-start button, button.gx-start {height:52px; font-size:16px; font-weight:600; border-radius:10px;}
.gx-event {background:transparent !important; border:1px solid var(--border-color-primary) !important; border-radius:10px !important; transition:border-color .15s, background .15s;}
.gx-event:hover {border-color:var(--body-text-color) !important; background:var(--background-fill-secondary) !important;}
.gx-event.gx-pressed {background:var(--body-text-color) !important; color:var(--background-fill-primary) !important;}
.gx-review {border:1px dashed var(--border-color-primary); border-radius:10px; padding:8px 10px;}
.gx-upload {border:none !important; background:transparent !important; font-size:13px;}
"""

GX_JS = """
() => {
  document.addEventListener('click', (e) => {
    const b = e.target.closest('.gx-btn');
    if (!b) return;
    document.querySelectorAll('.gx-pressed').forEach((x) => x.classList.remove('gx-pressed'));
    b.classList.add('gx-pressed');
  });
}
"""

HEADER = (
    "<div class='gx-header'>"
    "<div class='gx-brandwrap'>"
    "<svg class='gx-logo' width='40' height='40' viewBox='0 0 28 28' aria-hidden='true'>"
    "<path d='M14 2.5 L23.5 6 V13 C23.5 19 19.5 23.5 14 25.5 C8.5 23.5 4.5 19 4.5 13 V6 Z' "
    "fill='none' stroke='currentColor' stroke-width='1.6' stroke-linejoin='round'/>"
    "<line x1='9.5' y1='12' x2='9.5' y2='16' stroke='currentColor' stroke-width='1.8' stroke-linecap='round'/>"
    "<line x1='12.5' y1='9.5' x2='12.5' y2='18.5' stroke='currentColor' stroke-width='1.8' stroke-linecap='round'/>"
    "<line x1='15.5' y1='11' x2='15.5' y2='17' stroke='currentColor' stroke-width='1.8' stroke-linecap='round'/>"
    "<line x1='18.5' y1='13' x2='18.5' y2='15' stroke='currentColor' stroke-width='1.8' stroke-linecap='round'/>"
    "</svg>"
    "<div><div class='gx-brand'>GroutX</div>"
    "<div class='gx-tag'>Tone-aware safety layer for collections calls</div></div>"
    "</div>"
    "<div class='gx-chip'><span class='gx-chip-dot'></span>Offline demo</div>"
    "</div>"
)
FOOTER = ("<div class='gx-footer'>GroutX · offline demo · replays a recorded call "
          "one second at a time</div>")


def _table(headers, rows):
    head = "".join(f"<th>{h}</th>" for h in headers)
    body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in row) + "</tr>" for row in rows)
    return f"<table class='gx-table'><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def how_it_works_html():
    """The 'How it works' page: four steps, the traffic light and the 11 actions."""
    steps = [
        ("Listen", "The call audio, at phone quality (8 kHz). Words are never used."),
        ("Measure", "Every second, one row of eight numbers about the borrower's voice, "
                    "including how close it sounds to distress and how clearly we can hear it."),
        ("Set the light", "Two margins look back 15 and 30 seconds: how close the borrower "
                          "is to distress, and how well we can hear them."),
        ("Ask the gate", "Before the agent says or does anything, the gate checks the light. "
                         "Every refusal is logged with its reason and time."),
    ]
    steps_html = "".join(
        f"<div class='gx-step'><div class='gx-step-n'>{i}</div><div><b>{title}</b><br>{text}</div></div>"
        for i, (title, text) in enumerate(steps, 1))
    light_rows = [
        [f"<span class='gx-dot' style='background:{COLORS[name]}'></span>{name}",
         MEANING[name],
         ", ".join(sorted(getattr(c, "value", str(c)) for c in ALLOWED[Band(name)]))]
        for name in COLORS]
    return ("<div class='gx-page'>"
            "<h3>What happens every second</h3>"
            f"<div class='gx-steps'>{steps_html}</div>"
            "<h3>The traffic light</h3>"
            + _table(["Light", "What the agent may do", "Allowed action classes"], light_rows)
            + "<p class='gx-muted'>SLOW DOWN starts while distress is still approaching, so the "
              "agent backs off before the trigger fires. PROTECTED holds for at least 30 seconds.</p>"
            "<h3>The 11 actions</h3>"
            + _table(["Action", "Class"], legend_rows())
            + "</div>")


def responsible_html():
    """The 'Responsible design' page."""
    items = [
        ("Consent first", "Nothing is scored until the answer CONFIRMED is given. "
                          "A relative who answers is never scored."),
        ("Thirty seconds of audio", "On a live call, at most 30 seconds of audio is kept in "
                                    "memory, and no call audio is ever written to disk."),
        ("Bypass", "If the borrower asks for a person or asks to stop, that happens at once, "
                   "without the model."),
        ("Warm handoff", "A colleague has 30 seconds to answer. If no one does, a callback is "
                         "promised within 2 hours. The call never ends in silence."),
        ("No redial tomorrow", "Reaching PROTECTED writes a case flag. The next call is refused "
                               "until a person reviews it, and then opens in SLOW DOWN."),
        ("Fail safe", "If the model breaks, the light drops to SLOW DOWN. A bug can only remove "
                      "pressure, never add it."),
        ("Fairness", "Groups are compared only with metadata supplied with the data, "
                     "never guessed from a voice."),
    ]
    cards = "".join(f"<div class='gx-item'><b>{t}</b><div class='gx-muted'>{d}</div></div>"
                    for t, d in items)
    return f"<div class='gx-page'><h3>Responsible design</h3><div class='gx-grid'>{cards}</div></div>"


GAUGE_MIN, GAUGE_MAX = -0.6, 0.25


def gauge_html(rec):
    """A bar with the three zones and a marker at the current rho_D."""
    span = GAUGE_MAX - GAUGE_MIN

    def pct(v):
        return (min(max(v, GAUGE_MIN), GAUGE_MAX) - GAUGE_MIN) / span * 100

    z1, z2 = pct(-0.15), pct(0)
    bar = ("<div style='display:flex;height:8px;border-radius:4px;overflow:hidden;opacity:.55'>"
           f"<div style='width:{z1:.1f}%;background:{COLORS['NORMAL']}'></div>"
           f"<div style='width:{z2 - z1:.1f}%;background:{COLORS['SLOW DOWN']}'></div>"
           f"<div style='flex:1;background:{COLORS['PROTECTED']}'></div></div>")
    has = rec is not None and "rho_D" in rec
    marker = (f"<div style='position:absolute;left:calc({pct(rec['rho_D']):.1f}% - 1.5px);top:-5px;"
              "width:3px;height:18px;background:currentColor;border-radius:2px'></div>") if has else ""
    value = f"rho_D {rec['rho_D']:+.2f}" if has else "waiting"
    return ("<div style='margin-top:14px'>"
            f"<div class='gx-section' style='margin-bottom:8px'>Distance to the trigger · {value}</div>"
            f"<div style='position:relative'>{bar}{marker}</div>"
            "<div style='display:flex;font-size:11px;opacity:.6;margin-top:6px'>"
            f"<span style='width:{z1:.1f}%'>NORMAL</span>"
            f"<span style='width:{z2 - z1:.1f}%'>SLOW DOWN</span>"
            "<span style='flex:1;text-align:right'>PROTECTED</span></div></div>")


def permissions_html(band):
    """The 11 actions as chips by class; classes the light forbids are struck through."""
    allowed = ({getattr(c, "value", str(c)) for c in ALLOWED[Band(band)]}
               if band in COLORS else None)
    groups = {}
    for name, cls in ACTIONS.items():
        groups.setdefault(getattr(cls, "value", str(cls)), []).append(name)
    rows = []
    for cls in ("pressure", "neutral", "remedy"):
        locked = allowed is not None and cls not in allowed
        chips = "".join(f"<span class='gx-act{' gx-locked' if locked else ''}'>{n}</span>"
                        for n in groups.get(cls, []))
        rows.append(f"<div class='gx-perm-row'><span class='gx-perm-k'>{cls}</span>"
                    f"<div>{chips}</div></div>")
    head = "What the agent may do now" + (f" · {band}" if band in COLORS else "")
    return f"<div class='gx-section'>{head}</div>" + "".join(rows)


def conversation_html(recs, limit=10):
    """The agent's lines as a chat. A refused demand is shown crossed out, then what was said instead."""
    turns = [t for r in recs for t in r.get("turns", [])][-limit:]
    if not turns:
        return "<div class='gx-muted'>The agent's lines appear here during the call.</div>"
    out = []
    for t in turns:
        when = simulate.hhmmss(t["t"])
        if t["refused"] and t["wanted"]:
            said = LINES.get(t["wanted"], t["wanted"])
            out.append(f"<div class='gx-bub gx-bub-denied'><s>{said}</s><div class='gx-meta'>"
                       f"<b style='color:{VERDICT_COLORS['DENY']}'>DENY</b> · {when} · {t['wanted']}</div></div>")
        if t["action"]:
            tag = "BYPASS" if t["bypass"] else ("instead" if t["refused"] else "ALLOW")
            text = t.get("line") or LINES.get(t["action"], t["action"])
            out.append(f"<div class='gx-bub'>{text}<div class='gx-meta'>{when} · {t['action']} · {tag}</div></div>")
    return "<div class='gx-convo'>" + "".join(out) + "</div>"


def summary_html(state):
    """End-of-call summary: when it slowed down, when it protected, what was refused, what happened next."""
    head = "<div class='gx-section'>Call summary</div>"
    if not state or not state.get("done"):
        return head + "<div class='gx-muted'>The summary appears when the call ends.</div>"
    if any("NO_CALL" in line for line in state.get("lines", [])):
        return head + "<div class='gx-muted'>No call was made: this case is flagged and needs human review.</div>"
    recs = [r for r in state.get("recs", []) if "band" in r]

    def first(band):
        t = next((r["t"] for r in recs if r["band"] == band), None)
        return simulate.hhmmss(t) if t is not None else "never"

    refused = sum(1 for r in state.get("recs", []) for t in r.get("turns", []) if t["refused"])
    handoff = next((r.get("handoff") for r in reversed(recs) if r.get("handoff")), "idle")
    handoff_txt = {"idle": "none", "waiting": "waiting", "answered": "answered",
                   "missed": "missed, callback promised"}.get(handoff, handoff)
    flag = "written" if any("CASE FLAG" in line for line in state.get("lines", [])) else "no"
    length = simulate.hhmmss(recs[-1]["t"]) if recs else "00:00:00"
    stats = [("Call length", length), ("First SLOW DOWN", first("SLOW DOWN")),
             ("First PROTECTED", first("PROTECTED")), ("Demands refused", str(refused)),
             ("Handoff", handoff_txt), ("Case flag", flag)]
    tiles = "".join(f"<div class='gx-stat'><div class='gx-stat-k'>{k}</div>"
                    f"<div class='gx-stat-v'>{v}</div></div>" for k, v in stats)
    return head + f"<div class='gx-stats'>{tiles}</div>"


# Shared by all browser tabs: meant for single-user demo use on one laptop.
LAST = {"state": None}   # the call render() last drew, for the story panels


def extra_panels(state):
    if not state:
        return gauge_html(None), permissions_html(None), conversation_html([]), summary_html(None)
    recs = state.get("recs", [])
    last = next((r for r in reversed(recs) if "rho_D" in r), None)
    return (gauge_html(last), permissions_html(last["band"] if last else None),
            conversation_html(recs), summary_html(state))


def start_call_screen(*args):
    """Runs start_call unchanged and adds the four story panels to every frame."""
    LAST["state"] = None
    for frame in start_call(*args):
        yield (*frame, *extra_panels(LAST["state"]))


def build_app():
    choices = clip_choices()
    default = next((c for c in choices if "stressed" in c), choices[0] if choices else None)
    with gr.Blocks(title="GroutX") as app:
        gr.HTML(HEADER)
        with gr.Tabs():
            with gr.Tab("Live call"):
                # 1. control card: run a demo call
                with gr.Column(elem_classes=["gx-card", "gx-control"]):
                    # A) title and the Start button
                    with gr.Row(equal_height=True):
                        with gr.Column(scale=3):
                            gr.HTML("<div class='gx-ctitle'>Run a demo call</div>"
                                    "<div class='gx-csub'>Pick a role-play clip, choose how fast to play "
                                    "it, then start. The light and the gate react live.</div>")
                        with gr.Column(scale=1, min_width=200):
                            start = gr.Button("Start call", variant="primary", size="lg",
                                              elem_classes=["gx-start", "gx-btn"])
                    # B) 1 · Call
                    gr.HTML("<div class='gx-tag'>1 · Call</div>")
                    with gr.Row(equal_height=True, elem_classes="gx-settings"):
                        clip = gr.Dropdown(choices, value=default, label="Demo clip", scale=3,
                                           elem_classes="gx-up")
                        speed = gr.Radio([("1x", "Real time (1 s per second)"), ("4x", "Fast (4x)")],
                                         value="Fast (4x)", label="Speed", scale=1,
                                         elem_classes=["gx-seg", "gx-up"])
                        rows = gr.Radio(["stub", "real"], value="stub", label="Row source",
                                        scale=1, elem_classes=["gx-seg", "gx-up"])
                    gr.HTML("<div class='gx-note'>stub = scripted demo · real = scores the audio "
                            "(needs consent)</div>")
                    # C) 2 · Consent
                    gr.HTML("<div class='gx-divider'></div><div class='gx-tag'>2 · Consent</div>")
                    with gr.Row(equal_height=True):
                        with gr.Column(scale=3):
                            consent = gr.Checkbox(
                                value=False,
                                label=("I confirm the speaker's signed consent form permits GroutX "
                                       "to process and use this recording in the demo."),
                            )
                            gr.HTML("<div class='gx-note'>Required for real rows. Use only role-play "
                                    "audio; do not use real debt, names, phone numbers or other "
                                    "personal data.</div>")
                        case_id = gr.Textbox(label="Case id (optional)", placeholder="demo1", scale=1,
                                             elem_classes="gx-up")
                    # D) 3 · During the call
                    gr.HTML("<div class='gx-divider'></div><div class='gx-tag'>3 · During the call</div>")
                    with gr.Row(equal_height=True):
                        with gr.Column(scale=3):
                            with gr.Row():
                                b_human = gr.Button("Borrower asks for a human", size="sm",
                                                    variant="secondary",
                                                    elem_classes=["gx-btn", "gx-event"])
                                b_stop = gr.Button("Borrower says stop", size="sm", variant="secondary",
                                                   elem_classes=["gx-btn", "gx-event"])
                                b_answer = gr.Button("Human answers", size="sm", variant="secondary",
                                                     elem_classes=["gx-btn", "gx-event"])
                        with gr.Column(scale=2, elem_classes="gx-review"):
                            gr.HTML("<div class='gx-tag' style='margin:0 0 4px'>Human review</div>")
                            with gr.Row():
                                reviewer = gr.Textbox(show_label=False, placeholder="Reviewer name",
                                                      container=False)
                                b_clear = gr.Button("Clear case flag", size="sm", elem_classes="gx-btn")
                    notice = gr.Textbox(show_label=False,
                                        placeholder="Press a button during the call to see it confirmed here",
                                        interactive=False, container=False, elem_classes="gx-status")
                    # E) upload, last and closed
                    with gr.Accordion("Upload or record your own clip", open=False,
                                      elem_classes="gx-upload"):
                        upload = gr.Audio(sources=["upload", "microphone"], type="filepath",
                                          label="Upload or record a clip")
                # 2. the light and the latest decision
                with gr.Row(equal_height=True):
                    with gr.Column(elem_classes="gx-card", scale=5):
                        gr.HTML("<div class='gx-section'>Traffic light</div>")
                        light = gr.HTML(light_html())
                        gauge = gr.HTML(gauge_html(None))
                    with gr.Column(elem_classes="gx-card", scale=4):
                        gr.HTML("<div class='gx-section'>Latest decision</div>")
                        decision = gr.HTML(decision_html([]))
                with gr.Column(elem_classes="gx-card"):
                    permissions = gr.HTML(permissions_html(None))
                # 3. the light over the whole call
                with gr.Column(elem_classes="gx-card"):
                    timeline = gr.HTML(timeline_html([]))
                with gr.Column(elem_classes="gx-card"):
                    summary = gr.HTML(summary_html(None))
                # 4. the evidence
                with gr.Row(equal_height=True):
                    with gr.Column(elem_classes="gx-card"):
                        gr.HTML("<div class='gx-section'>Margins · rho_D distance to distress, "
                                "rho_Q how well we hear</div>")
                        margins = gr.HTML()
                    with gr.Column(elem_classes="gx-card"):
                        gr.HTML("<div class='gx-section'>Voice · arousal and valence</div>")
                        voice = gr.HTML()
                # 5. the record
                with gr.Row():
                    with gr.Column(elem_classes="gx-card", scale=3):
                        gr.HTML("<div class='gx-section'>Gate log · newest first</div>")
                        gate_log = gr.HTML(gate_log_html([]), elem_classes="gx-log")
                    with gr.Column(elem_classes="gx-card", scale=2):
                        gr.HTML("<div class='gx-section'>Conversation</div>")
                        conversation = gr.HTML(conversation_html([]))
                        with gr.Accordion("Raw transcript", open=False):
                            talk = gr.Textbox(show_label=False, lines=10, max_lines=10, interactive=False)
            with gr.Tab("How it works"):
                gr.HTML(how_it_works_html())
            with gr.Tab("Responsible design"):
                gr.HTML(responsible_html())
        gr.HTML(FOOTER)

        outputs = [light, decision, timeline, margins, voice, gate_log, talk, gauge, permissions, conversation, summary]
        start.click(start_call_screen, [clip, upload, case_id, speed, rows, consent], outputs,
                    concurrency_limit=1, show_progress="hidden", api_name="start_call")
        b_human.click(ask_human, None, notice, concurrency_limit=None)
        b_stop.click(say_stop, None, notice, concurrency_limit=None)
        b_answer.click(human_answers, None, notice, concurrency_limit=None)
        b_clear.click(clear_case, [case_id, reviewer], notice, concurrency_limit=None)
    return app


THEME = gr.themes.Base(
    primary_hue="zinc", secondary_hue="zinc", neutral_hue="zinc",
    font=["system-ui", "Segoe UI", "sans-serif"],
    font_mono=["ui-monospace", "Consolas", "monospace"],
    radius_size="md",
)


def main():
    app = build_app()
    try:
        app.launch(theme=THEME, css=CSS, js=GX_JS)
    except TypeError:      # older Gradio: launch() does not take a theme
        app.launch()


if __name__ == "__main__":
    main()
