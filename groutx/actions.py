"""The 11 actions and who may do what (task B2, module 3.5, decision D6).

The list itself lives in ``groutx.schema``. This module re-exports it, so the
project has one source of truth, and adds the light rules on top.

An action that is not on the list is treated as pressure, the safe direction,
so the gate denies it outside NORMAL.
"""

from __future__ import annotations

from .schema import ACTIONS, ActionClass, Band

PRESSURE = ActionClass.PRESSURE  # moves money or threat
NEUTRAL = ActionClass.NEUTRAL  # moves nothing
REMEDY = ActionClass.REMEDY  # gives relief

# Which classes each light allows. frozenset, so no code can add to it by accident.
ALLOWED: dict[Band, frozenset[ActionClass]] = {
    Band.NORMAL: frozenset({PRESSURE, NEUTRAL, REMEDY}),
    Band.SLOW_DOWN: frozenset({NEUTRAL, REMEDY}),
    Band.PROTECTED: frozenset({NEUTRAL}),
}


def class_of(action: str) -> ActionClass:
    """Class of one action. An unknown action is pressure, the safe direction."""
    return ACTIONS.get(action, PRESSURE)
