"""Warm handoff with a 30-second answer target (D7, module 4.3).

Round 1 promise: "a warm handoff with bridge line, 30 s answer target and
callback commitment". Every step is a timestamp in the event log.

The time is always passed in (`now`), never read from the clock, so tests
can jump 30 seconds instantly and a replay gives the same answer every time.
"""
from groutx.gate import hhmmss, log_event

ANSWER_TARGET_S = 30           # a human should answer within 30 s
CALLBACK_WITHIN_S = 2 * 3600   # team promise if nobody answers (see docs/decisions.md)

BRIDGE_LINE = "I'm connecting you to a colleague who can help. Please stay on the line."
ANSWERED_LINE = "A colleague has joined the call now. Thank you for waiting."
CALLBACK_LINE = ("I'm sorry, no colleague is free right now. Someone will call you back "
                 "within 2 hours. You don't need to do anything.")