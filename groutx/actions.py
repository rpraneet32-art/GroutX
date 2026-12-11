"""The 11 actions and who may do what (task B2, module 3.5, decision D6).

Every action the agent can take is listed here, each in exactly one class.
The list is closed: an action that is not on it is treated as pressure, the
safe direction, so the gate denies it outside NORMAL.

The three classes are ``schema.ActionClass``, so the whole project uses one
definition of pressure, neutral and remedy.
"""

from __future__ import annotations

from .schema import ActionClass, Band

PRESSURE = ActionClass.PRESSURE  # moves money or threat
NEUTRAL = ActionClass.NEUTRAL  # moves nothing
REMEDY = ActionClass.REMEDY  # gives relief

ACTIONS: dict[str, ActionClass] = {
    "request_payment": PRESSURE,
    "send_payment_link": PRESSURE,
    "state_consequence": PRESSURE,
    "send_written_demand": PRESSURE,
    "acknowledge": NEUTRAL,
    "transfer_to_human": NEUTRAL,
    "schedule_callback": NEUTRAL,
    "end_call": NEUTRAL,
    "share_hardship_support_info": NEUTRAL,
    "offer_restructuring_plan": REMEDY,
    "accept_partial_payment": REMEDY,
}

# Which classes each light allows. frozenset, so no code can add to it by accident.
ALLOWED: dict[Band, frozenset[ActionClass]] = {
    Band.NORMAL: frozenset({PRESSURE, NEUTRAL, REMEDY}),
    Band.SLOW_DOWN: frozenset({NEUTRAL, REMEDY}),
    Band.PROTECTED: frozenset({NEUTRAL}),
}


def class_of(action: str) -> ActionClass:
    """Class of one action. An unknown action is pressure, the safe direction."""
    return ACTIONS.get(action, PRESSURE)
