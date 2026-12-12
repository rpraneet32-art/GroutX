import pytest

from groutx.actions import ACTIONS
from groutx.dialogue import LINES, Agent
from groutx.gate import Verdict, check
from groutx.schema import Band


def deny_all(action, band, rho_d, t):
    return Verdict(False, action, f"deny: test gate '{action}'")


def allow_all(action, band, rho_d, t):
    return Verdict(True, action, f"allow: test gate '{action}'")


def counting_tools():
    calls = []

    def make(name):
        def tool(verdict):
            calls.append((name, verdict))
            return verdict.allowed
        return tool
    names = ("send_payment_link", "offer_restructuring_plan", "transfer_to_human")
    return calls, {n: make(n) for n in names}


def test_every_action_has_a_line():
    assert set(ACTIONS) == set(LINES)


def test_no_tool_runs_when_gate_denies():
    calls, tools = counting_tools()
    agent = Agent(gate=deny_all, tools=tools)
    for t in range(100):
        agent.step(t, Band.NORMAL, -0.3)
    assert calls == []


def test_tools_only_receive_matching_allow_verdicts():
    calls, tools = counting_tools()
    agent = Agent(gate=check, tools=tools)
    lights = [Band.NORMAL] * 30 + [Band.SLOW_DOWN] * 30 + [Band.PROTECTED] * 30
    for t, band in enumerate(lights):
        agent.step(t, band, -0.1)
    assert calls, "expected at least one tool call"
    for name, verdict in calls:
        assert verdict.allowed and verdict.action == name


def test_pressure_refused_in_slow_down_agent_offers_help():
    agent = Agent(gate=check)
    agent.step(0, Band.NORMAL, -0.3)               # acknowledge
    turn = agent.step(5, Band.SLOW_DOWN, -0.05)
    assert turn["wanted"] == "request_payment"
    assert turn["refused"].startswith("deny")
    assert turn["action"] == "offer_restructuring_plan" and turn["allowed"]


def test_nothing_but_neutral_in_protected():
    agent = Agent(gate=check)
    for t in range(0, 60, 5):
        turn = agent.step(t, Band.PROTECTED, 0.2)
        assert turn["action"] in {"transfer_to_human", "share_hardship_support_info",
                                  "schedule_callback"}


@pytest.mark.parametrize("band", [Band.NORMAL, Band.SLOW_DOWN, Band.PROTECTED, None])
def test_bypass_works_in_every_light(band):
    calls, tools = counting_tools()
    agent = Agent(gate=deny_all, tools=tools)      # the gate denies everything...
    if band is not None:
        agent.step(0, band, -0.1)
    turn = agent.bypass(1, "ask_human")            # ...but the bypass still gets through
    assert turn["action"] == "transfer_to_human"
    assert turn["allowed"] and turn["bypass"]
    assert calls[-1][0] == "transfer_to_human"


def test_bypass_works_without_any_rows():
    # The row source crashed: no row, no light. The borrower can still reach a human.
    agent = Agent(gate=deny_all)
    assert agent.bypass(0, "ask_human")["action"] == "transfer_to_human"


def test_stop_ends_the_call():
    agent = Agent(gate=allow_all)
    turn = agent.bypass(0, "stop")
    assert turn["action"] == "end_call" and agent.ended
    assert agent.step(10, Band.NORMAL, -0.3) is None


def test_agent_acts_at_most_every_5_seconds():
    agent = Agent(gate=allow_all)
    acted = [t for t in range(20) if agent.step(t, Band.NORMAL, -0.3)]
    assert acted == [0, 5, 10, 15]