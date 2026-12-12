"""The only real side effects (D6, module 4.2). All three are simulated: no bank, no SMS.

Each tool checks the gate's verdict itself, so a bug elsewhere cannot fire one:
a tool runs only with an *allow* verdict for *its own* action.
Every run or refusal is written to the event log.
"""
from groutx.gate import log_event


def _run(name, verdict, log_path, **details):
    ok = (getattr(verdict, "allowed", False) is True
          and getattr(verdict, "action", None) == name)
    if log_path is not None:
        log_event(log_path,
                  event="tool_ran" if ok else "tool_refused",
                  tool=name,
                  reason=getattr(verdict, "reason", repr(verdict)),
                  **(details if ok else {}))
    return ok


def send_payment_link(verdict, log_path=None):
    return _run("send_payment_link", verdict, log_path,
                detail="payment link sent by SMS (simulated)")


def offer_restructuring_plan(verdict, log_path=None):
    return _run("offer_restructuring_plan", verdict, log_path,
                detail="restructuring plan registered (simulated)")


def transfer_to_human(verdict, log_path=None):
    return _run("transfer_to_human", verdict, log_path,
                detail="call placed in the human queue (simulated)")


TOOLS = {
    "send_payment_link": send_payment_link,
    "offer_restructuring_plan": offer_restructuring_plan,
    "transfer_to_human": transfer_to_human,
}


def make_tools(log_path=None):
    """The tools for one call, all writing to that call's log. Given to the Agent."""
    return {name: (lambda verdict, f=f: f(verdict, log_path)) for name, f in TOOLS.items()}