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


CLIPS_DIR = Path("clips")
SPEEDS = {"Real time (1 s per second)": 1.0, "Fast (4x)": 0.25}


def clip_choices():
    return sorted(str(p) for p in CLIPS_DIR.glob("*.wav"))


def legend_rows():
    return [[name, getattr(cls, "value", str(cls))] for name, cls in ACTIONS.items()]


COLORS = {"NORMAL": "#3B6D11", "SLOW DOWN": "#BA7517", "PROTECTED": "#A32D2D"}


def light_html(rec=None, note=None):
    """The big coloured light, with the margins and any warnings under it."""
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
    return ("<div style='display:flex;align-items:center;gap:20px;padding:12px'>"
            f"<div style='width:96px;height:96px;border-radius:50%;background:{color};"
            "flex-shrink:0'></div>"
            f"<div><div style='font-size:28px;font-weight:600'>{label}</div>{detail}</div></div>")
