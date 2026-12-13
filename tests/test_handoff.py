import json

import numpy as np
import soundfile as sf

from groutx import simulate
from groutx.dialogue import LINES
from groutx.handoff import BRIDGE_LINE, CALLBACK_WITHIN_S, Handoff

QUIET = lambda s: None


def read(log):
    return [json.loads(line) for line in log.read_text().splitlines()]


# ---- the clock on its own (time is passed in, so tests jump instantly) ----

def test_no_human_gives_missed_sla_at_exactly_30_seconds(tmp_path):
    h = Handoff(tmp_path / "call.jsonl")
    h.start(10)
    for now in range(11, 40):
        assert h.tick(now) is None          # 29 s: still waiting
    assert h.tick(40) is not None           # 30 s: missed
    assert h.state == "missed"
    assert h.callback_due == 40 + CALLBACK_WITHIN_S
    missed = [l for l in read(tmp_path / "call.jsonl") if l["event"] == "missed_sla"]
    assert len(missed) == 1 and missed[0]["waited_s"] == 30


def test_human_at_12_seconds(tmp_path):
    h = Handoff(tmp_path / "call.jsonl")
    h.start(10)
    assert h.answer(22) is not None
    assert h.answered_at - h.handoff_at == 12
    assert h.tick(60) is None               # answered: the clock no longer fires
    answered = [l for l in read(tmp_path / "call.jsonl") if l["event"] == "handoff_answered"]
    assert answered[0]["wait_s"] == 12 and answered[0]["within_target"] is True


def test_second_transfer_and_late_answer_are_ignored():
    h = Handoff()
    h.start(10)
    h.start(15)                             # a second request does not restart the clock
    assert h.handoff_at == 10
    h.tick(40)                              # missed
    assert h.answer(45) is None             # too late: the callback is already promised


def test_call_ending_while_waiting_still_promises_a_callback():
    h = Handoff()
    h.start(10)
    assert h.close(20) is not None
    assert h.state == "missed" and h.callback_due is not None


def test_agent_bridge_line_matches_handoff():
    assert LINES["transfer_to_human"] == BRIDGE_LINE



# ---- inside a replayed call ----

def make_wav(path, seconds):
    sf.write(path, np.zeros(seconds * 8000, dtype=np.float32), 8000)
    return path


def test_replay_human_answers(tmp_path):
    wav = make_wav(tmp_path / "calm.wav", 90)
    simulate.run(wav, log_dir=tmp_path / "logs", out=QUIET,
                 events={20: ["ask_human"], 32: ["human_answers"]})
    lines = read(next((tmp_path / "logs").glob("*.jsonl")))
    answered = [l for l in lines if l["event"] == "handoff_answered"]
    assert answered and answered[0]["wait_s"] == 12
    assert not any(l["event"] == "missed_sla" for l in lines)


def test_replay_nobody_answers_ends_with_callback(tmp_path):
    wav = make_wav(tmp_path / "calm.wav", 120)
    recs = simulate.run(wav, log_dir=tmp_path / "logs", out=QUIET,
                        events={20: ["ask_human"]})
    lines = read(next((tmp_path / "logs").glob("*.jsonl")))
    missed = [l for l in lines if l["event"] == "missed_sla"]
    assert missed and missed[0]["missed_at"] == 50
    assert recs[-1]["t"] == 50              # the call ended politely at the miss


def test_agent_is_quiet_while_waiting_for_a_human(tmp_path):
    wav = make_wav(tmp_path / "calm.wav", 120)
    recs = simulate.run(wav, log_dir=None, out=QUIET, events={20: ["ask_human"]})
    after = [t for r in recs if r["t"] > 20 for t in r.get("turns", [])]
    assert after == []                      # no payment requests while the borrower waits