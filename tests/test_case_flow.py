import numpy as np
import soundfile as sf

from groutx import case, simulate

QUIET = lambda s: None
PRESSURE = {"request_payment", "send_payment_link", "state_consequence", "send_written_demand"}


def make_wav(path, seconds=180):
    sf.write(path, np.zeros(seconds * 8000, dtype=np.float32), 8000)
    return path


def test_flag_refuse_clear_then_slow_down(tmp_path):
    cases = tmp_path / "cases"
    stressed = make_wav(tmp_path / "stressed.wav")   # stub replays "rising" -> reaches PROTECTED
    calm = make_wav(tmp_path / "calm.wav")

    # Call 1 reaches PROTECTED, so the flag file is written.
    recs = simulate.run(stressed, case_id="c1", cases_dir=cases, log_dir=None, out=QUIET)
    assert "PROTECTED" in [r["band"] for r in recs]
    assert (cases / "c1.json").exists()

    # Call 2, not cleared: refused before dialling. Nothing is scored.
    assert simulate.run(calm, case_id="c1", cases_dir=cases, log_dir=None, out=QUIET) == []

    # A human clears it. Call 3 opens in SLOW DOWN and never drops to NORMAL.
    case.clear_flag("c1", "reviewer", cases)
    recs = simulate.run(calm, case_id="c1", cases_dir=cases, log_dir=None, out=QUIET)
    lights = [r["band"] for r in recs]
    assert lights and "NORMAL" not in lights
    turns = [t for r in recs for t in r.get("turns", [])]
    assert not any(t["allowed"] and t["action"] in PRESSURE for t in turns)


def test_calm_call_writes_no_flag(tmp_path):
    cases = tmp_path / "cases"
    simulate.run(make_wav(tmp_path / "calm.wav"), case_id="c2", cases_dir=cases,
                 log_dir=None, out=QUIET)
    assert not (cases / "c2.json").exists()


def test_no_case_id_means_no_flag_folder(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    simulate.run(make_wav(tmp_path / "stressed.wav"), log_dir=None, out=QUIET)
    assert not (tmp_path / "cases").exists()