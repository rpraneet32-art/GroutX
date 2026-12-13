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
