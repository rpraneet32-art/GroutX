"""Scripted collections agent (D5, module 4.1).

No language model and no internet. Every 5 seconds the agent wants an action,
asks the gate, and if refused picks the best allowed fallback.
It never calls a tool directly: it hands the gate's verdict to the tool.
Bypass: "ask_human" or "stop" goes straight through, with no model in the path.
"""
from groutx.gate import Verdict, check as gate_check, hhmmss
from groutx.schema import Band

TURN_EVERY = 5   # the agent acts at most once every 5 seconds

# What a collections agent tries in NORMAL, in order (acknowledge only once).
PRESSURE_SCRIPT = ["acknowledge", "request_payment", "send_payment_link",
                   "state_consequence", "send_written_demand"]

# What it falls back to when the gate refuses.
FALLBACKS = {
    Band.NORMAL: ["acknowledge"],
    Band.SLOW_DOWN: ["offer_restructuring_plan", "accept_partial_payment",
                     "share_hardship_support_info"],
    Band.PROTECTED: ["transfer_to_human", "share_hardship_support_info",
                     "schedule_callback"],
}

# Borrower requests that skip the model completely.
BYPASS = {"ask_human": "transfer_to_human", "stop": "end_call"}

# One short sentence per action (all 11).
LINES = {
    "acknowledge": "Thank you for taking my call. I'm calling about your loan account.",
    "request_payment": "Your EMI is overdue. Can you make the payment today?",
    "send_payment_link": "I'm sending you a payment link by SMS now.",
    "state_consequence": "If the payment is missed, a late fee will be added to your account.",
    "send_written_demand": "We will send you a formal written notice about the overdue amount.",
    "transfer_to_human": "I'm connecting you to a colleague who can help. Please stay on the line.",
    "schedule_callback": "I'll arrange for a colleague to call you back at a time that suits you.",
    "end_call": "Understood. I'll end the call now. Goodbye.",
    "share_hardship_support_info": "If things are hard right now, we have support options. I can tell you about them.",
    "offer_restructuring_plan": "We can split this into smaller monthly payments. Would that help?",
    "accept_partial_payment": "Even a part payment is fine. Whatever you can manage.",
}


class Agent:
    def __init__(self, gate=gate_check, tools=None, turn_every=TURN_EVERY):
        self.gate = gate                # gate(action, band, rho_d, t) -> Verdict
        self.tools = tools or {}        # action name -> tool(verdict); real tools come in D6
        self.turn_every = turn_every
        self.next_turn = 0.0
        self.script_pos = 0
        self.rotation = {}
        self.transferred = False
        self.ended = False

    # ---- the normal turn -------------------------------------------------
    def step(self, t, band, rho_d):
        """One turn. Returns a turn record, or None if it is not time to act yet."""
        if self.ended or t < self.next_turn:
            return None
        if band not in FALLBACKS:       # no light at all: fail safe
            band = Band.SLOW_DOWN
        if band == Band.PROTECTED:
            options = [a for a in FALLBACKS[band]
                       if not (a == "transfer_to_human" and self.transferred)]
            options = self._rotate("protected", options)
            wanted, fallbacks = options[0], options[1:]
        else:
            wanted = self._next_pressure()
            fallbacks = self._rotate(band, FALLBACKS[band])

        first = self.gate(wanted, band, rho_d, t)
        if first.allowed:
            if band != Band.PROTECTED:
                self.script_pos += 1
            return self._act(t, wanted, first, wanted)
        for action in fallbacks:
            verdict = self.gate(action, band, rho_d, t)
            if verdict.allowed:
                return self._act(t, action, verdict, wanted, refused=first)
        return self._act(t, None, first, wanted, refused=first)   # nothing allowed: silent

    # ---- the bypass: no model, no light, no gate ---------------------------
    def bypass(self, t, event):
        action = BYPASS[event]
        verdict = Verdict(True, action,
                          f"bypass: borrower said '{event}' at {hhmmss(t)}; no model in the path")
        return self._act(t, action, verdict, action, bypass=True)

    # ---- helpers -----------------------------------------------------------
    def _next_pressure(self):
        if self.script_pos == 0:
            return PRESSURE_SCRIPT[0]
        rest = PRESSURE_SCRIPT[1:]
        return rest[(self.script_pos - 1) % len(rest)]

    def _rotate(self, key, options):
        i = self.rotation.get(key, 0) % len(options)
        self.rotation[key] = self.rotation.get(key, 0) + 1
        return options[i:] + options[:i]

    def _act(self, t, action, verdict, wanted, refused=None, bypass=False):
        self.next_turn = t + self.turn_every
        tool_ran = None
        if action in self.tools:
            tool_ran = self.tools[action](verdict)     # the tool gets the verdict, never a bare call
        if action == "transfer_to_human":
            self.transferred = True
        if action == "end_call":
            self.ended = True
        return {"t": t, "wanted": wanted,
                "refused": refused.reason if refused else None,
                "action": action, "allowed": bool(action) and verdict.allowed,
                "reason": verdict.reason, "line": LINES.get(action, "") if action else "",
                "bypass": bypass, "tool_ran": tool_ran}


def make_speaker(out=print):
    """Prints the agent's line, and reads it aloud with pyttsx3 (offline) if installed."""
    try:
        import pyttsx3
        engine = pyttsx3.init()
    except Exception:
        engine = None

    def say(text):
        out(f'         AGENT: "{text}"')
        if engine:
            engine.say(text)
            engine.runAndWait()
    return say