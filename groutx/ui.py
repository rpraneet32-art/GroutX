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
    """The big coloured light, what it allows, the margins and any warnings."""
    if rec is None:
        label, color, detail = note or "Waiting", "#5E5E5E", ""
    elif "error" in rec:
        label, color = rec["band"], COLORS["SLOW DOWN"]
        detail = "<div style='font-size:13px'>model failed: safe mode, no pressure</div>"
    else:
        label, color = rec["band"], COLORS.get(rec["band"], "#5E5E5E")
        flags = []
        if rec.get("latched"):
            flags.append("latched: stays PROTECTED for 30 s")
        if rec.get("protection_unavailable"):
            flags.append("protection unavailable: cannot hear clearly")
        if rec.get("handoff") not in (None, "idle"):
            flags.append(f"handoff: {rec['handoff']}")
        detail = (f"<div style='font-size:15px'>{simulate.hhmmss(rec['t'])} &nbsp; "
                  f"rho_D = {rec['rho_D']:+.2f} &nbsp; rho_Q = {rec['rho_Q']:+.2f}</div>"
                  + "".join(f"<div style='font-size:13px'>{f}</div>" for f in flags))
    if note and rec is not None:
        detail += f"<div style='font-size:13px'>{note}</div>"
    meaning = MEANING.get(label, "")
    return ("<div style='display:flex;align-items:center;gap:20px;padding:12px'>"
            f"<div style='width:110px;height:110px;border-radius:50%;background:{color};"
            f"box-shadow:0 0 24px {color};flex-shrink:0'></div>"
            f"<div><div style='font-size:30px;font-weight:700'>{label}</div>"
            f"<div style='font-size:16px;margin-bottom:4px'>{meaning}</div>{detail}</div></div>")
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
    for gy, glabel in guides:
        parts.append(f"<line x1='{pad}' x2='{w - pad}' y1='{y(gy):.1f}' y2='{y(gy):.1f}' "
                     "stroke='#888' stroke-dasharray='4 4' stroke-width='1'/>")
        parts.append(f"<text x='{w - pad}' y='{y(gy) - 4:.1f}' text-anchor='end' "
                     f"font-size='11' fill='#888'>{glabel}</text>")
    for i, (label, color, values) in enumerate(series):
        if len(values) > 1:
            pts = " ".join(f"{x(j):.1f},{y(v):.1f}" for j, v in enumerate(values))
            parts.append(f"<polyline points='{pts}' fill='none' stroke='{color}' stroke-width='2'/>")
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
    recs = [r for r in state["recs"] if "rho_D" in r]
    last = state["recs"][-1] if state["recs"] else None
    note = None
    if any("NO_CALL" in line for line in state["lines"]):
        note = "No call: this case needs human review"
    elif state.get("error"):
        note = "Error: see the transcript"
    light = light_html(last, note)
    margins = line_chart(
        [("rho_D", "#A32D2D", [r["rho_D"] for r in recs]),
         ("rho_Q", "#185FA5", [r["rho_Q"] for r in recs])],
        -0.8, 0.5, guides=[(0, "trigger 0"), (-0.15, "slow down -0.15")],
        zones=[(-0.8, -0.15, COLORS["NORMAL"]), (-0.15, 0, COLORS["SLOW DOWN"]),
               (0, 0.5, COLORS["PROTECTED"])])
    voice = line_chart(
        [("arousal", "#993C1D", [r.get("arousal", 0.0) for r in recs]),
         ("valence", "#0F6E56", [r.get("valence", 0.0) for r in recs])],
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
    """One small coloured block per second: shows that amber came before red."""
    blocks = "".join(
        f"<div title='{simulate.hhmmss(r['t'])} {r['band']}' "
        f"style='flex:1;min-width:2px;height:18px;background:{COLORS.get(r['band'], '#5E5E5E')}'></div>"
        for r in recs if "band" in r)
    if not blocks:
        blocks = "<div style='flex:1;height:18px;background:#5E5E5E;opacity:.3'></div>"
    return ("<div style='font-size:13px;margin:4px 0'>Light over the call</div>"
            f"<div style='display:flex;gap:1px;border-radius:4px;overflow:hidden'>{blocks}</div>")




VERDICT_COLORS = {"ALLOW": "#3B6D11", "DENY": "#A32D2D", "BYPASS": "#185FA5"}


def decision_html(recs):
    """The latest agent turn, big: a refusal is the moment the judges should see."""
    turns = [t for r in recs for t in r.get("turns", [])]
    if not turns:
        return "<div style='padding:12px;opacity:.7'>Latest decision: none yet</div>"
    t = turns[-1]
    when = simulate.hhmmss(t["t"])
    if t["bypass"]:
        verdict, headline, reason = "BYPASS", t["action"], t["reason"]
    elif t["refused"]:
        verdict, headline, reason = "DENY", t["wanted"], t["refused"]
        if t["action"]:
            reason += f"<br><b>Instead:</b> {t['action']}"
    else:
        verdict, headline, reason = "ALLOW", t["action"], t["reason"]
    color = VERDICT_COLORS[verdict]
    return (f"<div style='border:2px solid {color};border-radius:12px;padding:12px 16px'>"
            f"<div style='font-size:13px;opacity:.8'>Latest decision · {when}</div>"
            f"<div style='font-size:26px;font-weight:700;color:{color}'>{verdict}</div>"
            f"<div style='font-size:17px;font-family:monospace'>{headline}</div>"
            f"<div style='font-size:13px;margin-top:6px'>{reason}</div></div>")




def gate_log_html(rows):
    """The gate log as a table with coloured verdict badges. rows come from gate_rows()."""
    if not rows:
        return "<div style='opacity:.7;padding:8px'>Gate log: no decisions yet</div>"
    cells = "".join(
        "<tr>"
        f"<td style='padding:6px 10px;white-space:nowrap'>{when}</td>"
        f"<td style='padding:6px 10px;font-family:monospace'>{action}</td>"
        f"<td style='padding:6px 10px'><span style='background:{VERDICT_COLORS.get(verdict, '#5E5E5E')};"
        f"color:white;border-radius:6px;padding:2px 8px;font-weight:600'>{verdict}</span></td>"
        f"<td style='padding:6px 10px;font-size:13px'>{reason}</td></tr>"
        for when, action, verdict, reason in rows)
    return ("<div style='font-size:14px;margin-bottom:6px'>Gate log (newest first)</div>"
            "<table style='width:100%;border-collapse:collapse'>"
            "<tr style='text-align:left;opacity:.8'><th style='padding:6px 10px'>time</th>"
            "<th style='padding:6px 10px'>action</th><th style='padding:6px 10px'>verdict</th>"
            "<th style='padding:6px 10px'>reason</th></tr>"
            f"{cells}</table>")


def build_app():
    choices = clip_choices()
    default = next((c for c in choices if "stressed" in c), choices[0] if choices else None)
    with gr.Blocks(title="GroutX demo") as app:
        gr.Markdown("Listens to the borrower's **tone**, not their words. Every second it sets a "
                    "traffic light, and the agent must ask the gate before every action.")
        with gr.Row():
            with gr.Column(scale=1):
                clip = gr.Dropdown(choices, value=default, label="Demo clip")
                with gr.Accordion("More options: upload or record a clip", open=False):
                    upload = gr.Audio(sources=["upload", "microphone"], type="filepath",
                                      label="Upload or record a clip")
                rows = gr.Radio(["stub", "real"], value="stub", label="Row source",
                                info="Stub rows show the scripted demo. Real rows score the audio.")
                consent = gr.Checkbox(
                    value=False,
                    label=("I confirm the speaker's signed consent form permits GroutX "
                           "to process and use this recording in the demo."),
                    info=("Required for real rows. Use only role-play audio; do not use "
                          "real debt, names, phone numbers or other personal data."),
                )
                case_id = gr.Textbox(label="Case id (optional)", placeholder="demo1")
                speed = gr.Radio(list(SPEEDS), value="Fast (4x)", label="Replay speed")
                start = gr.Button("Start call", variant="primary")
                with gr.Row():
                    b_human = gr.Button("Borrower asks for a human")
                    b_stop = gr.Button("Borrower says stop")
                b_answer = gr.Button("Human answers")
                reviewer = gr.Textbox(label="Reviewer name")
                b_clear = gr.Button("Clear case flag")
                notice = gr.Textbox(label="Last button", interactive=False)
            with gr.Column(scale=2):
                with gr.Row():
                    light = gr.HTML(light_html())
                    decision = gr.HTML(decision_html([]))
                timeline = gr.HTML(timeline_html([]))
                gr.Markdown("**Margins**: rho_D = distance to distress · rho_Q = how well we hear")
                margins = gr.HTML()
                gr.Markdown("**Voice**: arousal and valence")
                voice = gr.HTML()
                talk = gr.Textbox(label="Call transcript", lines=10, max_lines=10,
                                  interactive=False)
                gate_log = gr.HTML(gate_log_html([]))
            with gr.Accordion("The 11 actions the agent can take", open=False):
                gr.Dataframe(headers=["action", "class"], value=legend_rows(),
                             label="The 11 actions", interactive=False)
        outputs = [light, decision, timeline, margins, voice, gate_log, talk]
        start.click(start_call, [clip, upload, case_id, speed, rows, consent], outputs,
                    concurrency_limit=1, show_progress="hidden")
        b_human.click(ask_human, None, notice, concurrency_limit=None)
        b_stop.click(say_stop, None, notice, concurrency_limit=None)
        b_answer.click(human_answers, None, notice, concurrency_limit=None)
        b_clear.click(clear_case, [case_id, reviewer], notice, concurrency_limit=None)
    return app


THEME = gr.themes.Soft(primary_hue="orange", neutral_hue="slate")


def main():
    app = build_app()
    try:
        app.launch(theme=THEME)
    except TypeError:      # older Gradio: launch() does not take a theme
        app.launch()


if __name__ == "__main__":
    main()
