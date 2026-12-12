import json

import pytest

from groutx import simulate, tools
from groutx.gate import Verdict

NAMES = list(tools.TOOLS)


def read(log):
    return [json.loads(line) for line in log.read_text().splitlines()]


@pytest.mark.parametrize("name", NAMES)
def test_deny_verdict_is_refused_and_logged(name, tmp_path):
    log = tmp_path / "call.jsonl"
    verdict = Verdict(False, name, f"deny: test '{name}'")
    assert tools.TOOLS[name](verdict, log) is False
    line = read(log)[-1]
    assert line["event"] == "tool_refused" and line["tool"] == name
    assert line["reason"].startswith("deny")


@pytest.mark.parametrize("name", NAMES)
def test_allow_verdict_runs_and_is_logged(name, tmp_path):
    log = tmp_path / "call.jsonl"
    verdict = Verdict(True, name, f"allow: test '{name}'")
    assert tools.TOOLS[name](verdict, log) is True
    assert read(log)[-1]["event"] == "tool_ran"


@pytest.mark.parametrize("name", NAMES)
def test_allow_for_a_different_action_is_refused(name, tmp_path):
    log = tmp_path / "call.jsonl"
    verdict = Verdict(True, "acknowledge", "allow: 'acknowledge' ...")   # right answer, wrong action
    assert tools.TOOLS[name](verdict, log) is False


@pytest.mark.parametrize("name", NAMES)
def test_no_verdict_at_all_is_refused(name):
    assert tools.TOOLS[name](None) is False
    assert tools.TOOLS[name]("allow") is False


def test_in_a_full_call_tools_only_run_after_an_allow(tmp_path):
    wav = tmp_path / "stressed.wav"
    import numpy as np, soundfile as sf
    sf.write(wav, np.zeros(180 * 8000, dtype=np.float32), 8000)
    simulate.run(wav, log_dir=tmp_path / "logs", out=lambda s: None)
    lines = read(next((tmp_path / "logs").glob("*.jsonl")))
    ran = [l for l in lines if l["event"] == "tool_ran"]
    assert ran, "expected at least one tool to run"
    assert all(l["reason"].startswith(("allow", "bypass")) for l in ran)