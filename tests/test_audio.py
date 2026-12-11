"""Tests for groutx.audio (work units 1.1 ingest and 1.2 vad).

Every test but the last uses a generated tone, so the expected answer is
exact. The last one is the 1.2 exit test on a recorded, hand-labelled clip.
"""

import json
import math
import pathlib

import numpy as np
import pytest
import soundfile as sf

from groutx import audio

SR = 8_000


def _tone(path, seconds, freq=440.0, sr=SR, channels=1):
    t = np.arange(int(seconds * sr)) / sr
    x = 0.5 * np.sin(2 * math.pi * freq * t)
    if channels > 1:
        x = np.stack([x] * channels, axis=1)
    sf.write(path, x, sr)
    return path


def test_180_seconds_gives_177_windows(tmp_path):
    clip = audio.ingest(_tone(tmp_path / "clip.wav", 180.0, sr=16_000))
    assert clip.sample_rate == 8_000
    assert clip.channels == 1
    assert clip.duration_s == pytest.approx(180.0, abs=1e-6)
    assert clip.n_windows == 177
    assert clip.windows.shape == (177, audio.WINDOW_SAMPLES)


def test_window_count_is_arithmetic():
    assert audio.n_windows(180 * SR) == 177
    assert audio.n_windows(4 * SR) == 1
    assert audio.n_windows(3 * SR) == 0


def test_short_clip_gives_the_right_count(tmp_path):
    clip = audio.ingest(_tone(tmp_path / "short.wav", 10.5))
    assert clip.n_windows == 7  # 1 + (10.5 - 4)


def test_stereo_becomes_mono(tmp_path):
    clip = audio.ingest(_tone(tmp_path / "stereo.wav", 8.0, channels=2))
    assert clip.channels == 1
    assert clip.windows.ndim == 2
    assert clip.windows.shape[1] == audio.WINDOW_SAMPLES


def test_band_filter_drops_low_tone(tmp_path):
    low = audio.ingest(_tone(tmp_path / "low.wav", 6.0, freq=100.0))
    mid = audio.ingest(_tone(tmp_path / "mid.wav", 6.0, freq=1_000.0))
    assert np.abs(mid.windows).max() > 10 * np.abs(low.windows).max()


def test_mulaw_round_trip_is_close_and_finite():
    x = np.linspace(-1.0, 1.0, 1_000)
    y = audio.mulaw_round_trip(x)
    assert np.isfinite(y).all()
    assert np.abs(y).max() <= 1.0
    # 8-bit mu-law has one step of about 1/50 at full scale, and a
    # full-scale sample decodes to 0.980, which is correct for G.711.
    assert np.abs(y - x).max() < 0.02
    assert np.abs(y).max() >= 0.98


def test_bad_samples_do_not_become_nan():
    x = np.array([0.0, np.nan, np.inf, -np.inf, 2.0, -2.0])
    y = audio.repair_clip(x)
    assert np.isfinite(y).all()
    assert y.max() <= 1.0 and y.min() >= -1.0


def test_cli_prints_8k_and_177(tmp_path, capsys):
    path = _tone(tmp_path / "clip.wav", 180.0)
    assert audio.main([str(path)]) == 0
    out = capsys.readouterr().out
    assert '"sample_rate": 8000' in out
    assert '"n_windows": 177' in out


# --- 1.2 voice activity: a tone is speech, zeros are silence ---------------


def _wave(seconds, freq=440.0, amp=0.5, sr=SR):
    t = np.arange(int(seconds * sr)) / sr
    return amp * np.sin(2 * math.pi * freq * t)


def test_silence_is_not_voiced():
    frac = audio.voiced_per_second(np.zeros(30 * SR))
    assert frac.shape == (30,)
    assert frac.max() == 0.0
    assert audio.low_audibility(frac).all()


def test_tone_is_voiced_every_second():
    frac = audio.voiced_per_second(_wave(8.0))
    assert frac.shape == (8,)
    assert frac.mean() > 0.95
    assert not audio.low_audibility(frac).any()


def test_mixed_clip_marks_where_the_speech_is():
    x = np.concatenate([_wave(4.0), np.zeros(4 * SR)])
    frac = audio.voiced_per_second(x)
    assert frac.shape == (8,)
    assert frac[:3].min() > 0.9  # tone seconds
    assert frac[5:].max() < 0.1  # silence seconds


def test_quiet_tone_is_low_audibility():
    # 0.0005 full scale is about -69 dB, under the -60 dB silence gate.
    frac = audio.voiced_per_second(_wave(6.0, amp=0.0005))
    assert frac.max() < audio.LOW_VOICED
    assert audio.low_audibility(frac).all()


def test_the_20_percent_rule():
    marks = audio.low_audibility(np.array([0.19, 0.20, 0.21, 0.9]))
    assert marks.tolist() == [True, False, False, False]


def test_one_share_per_window(tmp_path):
    clip = audio.ingest(_tone(tmp_path / "clip.wav", 180.0))
    assert clip.voiced_s.shape == (180,)
    assert clip.voiced_w.shape == (177,)
    assert clip.voiced_w.min() > 0.9


def test_cli_voiced_flag_prints_one_line_per_second(tmp_path, capsys):
    path = _tone(tmp_path / "clip.wav", 10.0)
    assert audio.main([str(path), "--voiced"]) == 0
    lines = capsys.readouterr().out.strip().splitlines()
    assert len(lines) == 2
    assert len(json.loads(lines[1])) == 10


# --- 1.2 exit test: the hand-labelled 60 s clip ----------------------------

CLIP_DIR = pathlib.Path(__file__).resolve().parent.parent / "clips"
CLIP = CLIP_DIR / "vad_60s.wav"
LABEL = CLIP_DIR / "vad_60s.label.txt"


@pytest.mark.skipif(not CLIP.exists(), reason="the 60 s labelled clip is not here")
def test_hand_labelled_60s_clip():
    """The exit test for 1.2: the voiced share sits near the hand label."""
    label = np.array([int(x) for x in LABEL.read_text().split()])
    frac = audio.ingest(str(CLIP)).voiced_s
    assert frac.size == label.size == 60
    gap = abs(frac.mean() - label.mean()) * 100
    assert gap < 10.0, f"gap to the label is {gap:.1f} points"
    agree = ((frac >= 0.5).astype(int) == label).mean()
    assert agree > 0.95, f"only {agree:.0%} of seconds agree with the label"


# --- 1.4 retention: the ring buffer ---------------------------------------


def test_ring_never_exceeds_30_s():
    """Three minutes of call, one second at a time: the ring stays at 30 s."""
    ring = audio.Retention()
    assert ring.capacity == audio.RETENTION_SAMPLES == 30 * SR
    sizes = []
    for second in range(180):
        ring.push(np.full(SR, second / 1000.0, dtype=np.float32))
        sizes.append(ring.n_samples)
        assert ring.n_samples <= audio.RETENTION_SAMPLES
    assert max(sizes) == audio.RETENTION_SAMPLES
    assert ring.n_samples == audio.RETENTION_SAMPLES
    assert ring.seconds == pytest.approx(30.0)


def test_ring_keeps_the_newest_audio_in_order():
    """After 90 s, the ring holds exactly the last 30 s, oldest first."""
    ring = audio.Retention()
    x = np.arange(90 * SR, dtype=np.float32) / SR
    for second in range(90):
        ring.push(x[second * SR : (second + 1) * SR])
    assert np.array_equal(ring.read(), x[-30 * SR :])


def test_ring_survives_odd_push_sizes():
    """A push can be 1 sample or 40 s. The answer must not depend on the cut."""
    rng = np.random.default_rng(3)
    x = rng.standard_normal(70 * SR).astype(np.float32)
    ring = audio.Retention()
    cut = 0
    for size in [1, 7_999, 12, 40 * SR, 3, SR, 5_000]:
        ring.push(x[cut : cut + size])
        cut += size
        assert ring.n_samples <= audio.RETENTION_SAMPLES
    assert np.array_equal(ring.read(), x[cut - 30 * SR : cut])


def test_window_is_empty_until_4_s_and_gives_the_newest_4_s():
    ring = audio.Retention()
    ring.push(np.ones(3 * SR, dtype=np.float32))
    assert ring.window().size == 0
    ring.push(np.full(SR, 2.0, dtype=np.float32))
    assert np.array_equal(ring.window(), np.concatenate([np.ones(3 * SR), np.full(SR, 2.0)]).astype(np.float32))
    assert ring.read(seconds=0.5).size == SR // 2


def test_delete_zeroes_the_samples_and_leaves_no_file(tmp_path, monkeypatch):
    """The 1.4 exit test: a finished call leaves nothing behind."""
    monkeypatch.chdir(tmp_path)
    ring = audio.Retention()
    ring.push(np.full(20 * SR, 0.5, dtype=np.float32))
    assert ring.n_samples == 20 * SR

    ring.clear()

    assert ring.n_samples == 0
    assert ring.read().size == 0
    assert ring.is_empty
    assert not ring._buf.any(), "the samples are still in memory after delete"
    assert list(tmp_path.iterdir()) == [], "retention wrote a file to disk"

    ring.push(np.full(SR, 0.25, dtype=np.float32))
    assert ring.n_samples == SR  # the ring still works after a delete
