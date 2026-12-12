import numpy as np

from groutx.buffer import AudioBuffer, SR, SECONDS

LIMIT = SR * SECONDS  # 240,000 samples


def one_second(value=0.1):
    return np.full(SR, value, dtype=np.float32)


def test_never_holds_more_than_30_seconds():
    buf = AudioBuffer()
    for _ in range(100):                 # push 100 seconds
        buf.push(one_second())
        assert len(buf) <= LIMIT
    assert len(buf) == LIMIT


def test_old_audio_is_gone():
    buf = AudioBuffer()
    buf.push(one_second(0.9))            # second 1 is marked 0.9
    for _ in range(SECONDS):             # 30 more seconds of 0.1
        buf.push(one_second(0.1))
    assert not np.any(buf.last(SECONDS) == 0.9)


def test_last_returns_newest_audio():
    buf = AudioBuffer()
    for i in range(10):
        buf.push(one_second(i / 10))
    window = buf.last(4)
    assert len(window) == 4 * SR
    assert window[-1] == np.float32(0.9)   # newest second
    assert window[0] == np.float32(0.6)    # 4 seconds back


def test_last_early_in_call_returns_what_exists():
    buf = AudioBuffer()
    buf.push(one_second())
    assert len(buf.last(4)) == SR          # only 1 s exists so far


def test_clear_deletes_everything():
    buf = AudioBuffer()
    buf.push(one_second())
    buf.clear()
    assert len(buf) == 0


def test_no_audio_file_written(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)          # run inside an empty folder
    before = set(tmp_path.rglob("*"))
    buf = AudioBuffer()
    for _ in range(60):                  # a 60-second "call"
        buf.push(one_second())
        buf.last(4)
    buf.clear()
    after = set(tmp_path.rglob("*"))
    assert after == before               # no file appeared