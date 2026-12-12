import numpy as np
import soundfile as sf

from groutx import simulate

QUIET = lambda s: None   # hide printed lines during tests


def make_wav(path, seconds=180, sr=8000):
    sf.write(path, np.zeros(seconds * sr, dtype=np.float32), sr)
    return path


def test_e2_three_minutes_gives_177_rows_no_nan(tmp_path):
    wav = make_wav(tmp_path / "calm.wav")
    recs = simulate.run(wav, log_dir=tmp_path / "logs", out=QUIET)
    assert len(recs) == 177
    assert not simulate.has_nan(recs)


def test_log_has_one_line_per_second_plus_consent(tmp_path):
    wav = make_wav(tmp_path / "calm.wav")
    simulate.run(wav, log_dir=tmp_path / "logs", out=QUIET)
    logs = list((tmp_path / "logs").glob("*.jsonl"))
    assert len(logs) == 1
    assert len(logs[0].read_text().splitlines()) == 1 + 177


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