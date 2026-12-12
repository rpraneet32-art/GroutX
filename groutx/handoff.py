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




class Handoff:
    """One call's handoff: idle -> waiting -> answered, or waiting -> missed."""

    def __init__(self, log_path=None, target=ANSWER_TARGET_S, callback_within=CALLBACK_WITHIN_S):
        self.log_path = log_path
        self.target = target
        self.callback_within = callback_within
        self.state = "idle"
        self.handoff_at = None
        self.answered_at = None
        self.callback_due = None

    def _log(self, **fields):
        if self.log_path is not None:
            log_event(self.log_path, **fields)

    def start(self, now):
        """The transfer happened. The agent has just said the bridge line."""
        if self.state != "idle":
            return None                      # already transferring: ignore a second request
        self.state = "waiting"
        self.handoff_at = now
        self._log(event="handoff_start", handoff_at=now, bridge_line=BRIDGE_LINE,
                  target_s=self.target)
        return None

    def answer(self, now):
        """A human picked up. Returns the line to say, or None if nobody was waiting."""
        if self.state != "waiting":
            return None
        self.state = "answered"
        self.answered_at = now
        wait = now - self.handoff_at
        self._log(event="handoff_answered", handoff_at=self.handoff_at, answered_at=now,
                  wait_s=wait, within_target=wait < self.target)
        return ANSWERED_LINE

    
    
    def tick(self, now):
        """Call once a second. Returns the callback line when the 30 s run out."""
        if self.state == "waiting" and now - self.handoff_at >= self.target:
            return self._miss(now, f"no answer within {self.target} s")
        return None

    def close(self, now):
        """The call is ending. If someone is still waiting, commit to a callback."""
        if self.state == "waiting":
            return self._miss(now, "call ended before a colleague answered")
        return None

    def _miss(self, now, why):
        self.state = "missed"
        self.callback_due = now + self.callback_within
        self._log(event="missed_sla", handoff_at=self.handoff_at, missed_at=now,
                  waited_s=now - self.handoff_at, why=why,
                  callback_due_s=self.callback_due, callback_due=hhmmss(self.callback_due))
        return CALLBACK_LINE