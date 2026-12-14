import json

import numpy as np
import soundfile as sf

from groutx import simulate

QUIET = lambda s: None   # hide printed lines during tests
PRESSURE = {"request_payment", "send_payment_link", "state_consequence", "send_written_demand"}


def make_wav(path, seconds=180, sr=8000):
    sf.write(path, np.zeros(seconds * sr, dtype=np.float32), sr)
    return path


def read_log(folder):
    logs = list(folder.glob("*.jsonl"))
    assert len(logs) == 1
    return [json.loads(line) for line in logs[0].read_text().splitlines()]


def test_e2_three_minutes_gives_177_rows_no_nan(tmp_path):
    wav = make_wav(tmp_path / "calm.wav")
    recs = simulate.run(wav, log_dir=tmp_path / "logs", out=QUIET)
    assert len(recs) == 177
    assert not simulate.has_nan(recs)


def test_log_has_consent_seconds_and_gate_decisions(tmp_path):
    wav = make_wav(tmp_path / "calm.wav")
    simulate.run(wav, log_dir=tmp_path / "logs", out=QUIET)
    lines = read_log(tmp_path / "logs")
    assert lines[0]["event"] == "consent"
    assert sum(l["event"] == "second" for l in lines) == 177
    assert any(l["event"] == "gate" for l in lines)        # B's gate logged its decisions


def test_relative_scores_nothing(tmp_path):
    wav = make_wav(tmp_path / "calm.wav", seconds=30)
    assert simulate.run(wav, relative=True, log_dir=None, out=QUIET) == []


def test_row_source_crash_fails_safe():
    class Broken:
        def rows_from_file(self, path):
            raise RuntimeError("model crashed")
    recs = simulate.run("x.wav", source=Broken(), log_dir=None, out=QUIET)
    assert recs[-1]["band"] == "SLOW DOWN"


def test_replay_writes_no_audio(tmp_path, monkeypatch):
    wav = make_wav(tmp_path / "calm.wav", seconds=30)
    monkeypatch.chdir(tmp_path)
    simulate.run(wav, log_dir=tmp_path / "logs", out=QUIET)
    assert [p.name for p in tmp_path.rglob("*.wav")] == ["calm.wav"]


def test_scripted_events_file(tmp_path):
    ev = tmp_path / "events.txt"
    ev.write_text("5 ask_human\n# a comment\n45 human_answers\n")
    assert simulate.load_events(ev) == {5: ["ask_human"], 45: ["human_answers"]}


def test_bypass_from_events_file(tmp_path):
    wav = make_wav(tmp_path / "calm.wav", seconds=60)
    recs = simulate.run(wav, log_dir=None, out=QUIET, events={20: ["ask_human"]})
    turns = [t for r in recs for t in r.get("turns", [])]
    assert any(t["bypass"] and t["action"] == "transfer_to_human" for t in turns)


def test_e3_slow_down_before_protected_and_a_demand_denied(tmp_path):
    wav = make_wav(tmp_path / "stressed.wav")      # the stub replays "rising"
    recs = simulate.run(wav, log_dir=None, out=QUIET)
    lights = [r["band"] for r in recs]
    assert "PROTECTED" in lights
    assert lights.index("SLOW DOWN") < lights.index("PROTECTED")
    turns = [t for r in recs for t in r.get("turns", [])]
    assert any(t["refused"] and t["wanted"] in PRESSURE for t in turns)


def test_on_second_sees_every_second(tmp_path):
    wav = make_wav(tmp_path / "calm.wav", seconds=20)
    seen = []
    recs = simulate.run(wav, log_dir=None, out=QUIET, on_second=seen.append)
    assert seen == recs
    assert "arousal" in seen[0] and "valence" in seen[0]


def test_pace_waits_between_seconds(tmp_path):
    import time
    wav = make_wav(tmp_path / "calm.wav", seconds=8)    # 5 rows
    start = time.perf_counter()
    simulate.run(wav, log_dir=None, out=QUIET, pace=0.05)
    assert time.perf_counter() - start >= 0.2


def test_real_source_carries_consent():
    """The shipped real source passes consent, the same as conftest.py."""
    assert simulate.get_source("real").consent_response == "CONFIRMED"


def test_zero_rows_real_source_is_named(tmp_path, monkeypatch):
    """E2 must not print a silent zero when the real source scores nothing."""
    # Go back to the old bug: a real source that scores nothing.
    from groutx.heads import RealRows
    monkeypatch.setattr(simulate, "get_source",
                        lambda kind, scenario=None: RealRows())
    wav = make_wav(tmp_path / "calm.wav", seconds=30)
    lines = []
    recs = simulate.run(wav, rows="real", log_dir=None, out=lines.append)
    assert recs == []
    assert any(line.startswith("0 rows: the real row source returned nothing")
               for line in lines)


def test_relative_never_reaches_the_gate(tmp_path, monkeypatch):
    from groutx import gate
    calls = []
    real_check = gate.check
    monkeypatch.setattr(gate, "check", lambda *a, **k: calls.append(a) or real_check(*a, **k))
    wav = make_wav(tmp_path / "calm.wav", seconds=30)
    assert simulate.run(wav, relative=True, log_dir=None, out=QUIET) == []
    assert calls == []


def test_consent_is_logged_from_bs_state_machine(tmp_path):
    import json
    wav = make_wav(tmp_path / "calm.wav", seconds=10)
    simulate.run(wav, log_dir=tmp_path / "logs", out=QUIET)
    first = json.loads(next((tmp_path / "logs").glob("*.jsonl")).read_text().splitlines()[0])
    assert first["event"] == "consent"
    assert "CONFIRMED" in str(first["state"])
