"""Tests for groutx.quality (work unit 1.3).

The first tests use generated signals, so the expected answer is exact. The
last two run the exit test: clean against deliberately degraded audio.
"""

import math
import pathlib

import numpy as np
import pytest

from groutx import audio, quality

SR = 8_000
CLIP = pathlib.Path(__file__).resolve().parent.parent / "clips" / "vad_60s.wav"


def _tone(seconds, freq=440.0, amp=0.3, sr=SR):
    t = np.arange(int(seconds * sr)) / sr
    return amp * np.sin(2 * math.pi * freq * t)


def _speech(seconds, amp=0.3, sr=SR):
    """A tone with gaps. q needs quiet frames to read a noise floor."""
    burst = np.concatenate([_tone(0.5, amp=amp), np.zeros(int(0.5 * sr))])
    return np.tile(burst, int(seconds))


def test_q_is_one_per_second_and_in_range():
    q = quality.quality_per_second(_tone(12.0))
    assert q.shape == (12,)
    assert np.isfinite(q).all()
    assert q.min() >= 0.0 and q.max() <= 1.0


def test_a_clean_line_scores_high():
    assert quality.quality_per_second(_speech(10.0)).mean() > 0.8


def test_silence_is_not_trusted():
    assert quality.quality_per_second(np.zeros(10 * SR)).max() < 0.1


def test_noise_lowers_q():
    rng = np.random.default_rng(1)
    clean = _speech(10.0)
    noisy = clean + 0.15 * rng.standard_normal(clean.size)
    gap = quality.quality_per_second(clean).mean() - quality.quality_per_second(noisy).mean()
    assert gap > 0.15


def test_clipping_lowers_q():
    clean = _speech(10.0)
    clipped = np.clip(clean * 6.0, -1.0, 1.0)
    gap = quality.quality_per_second(clean).mean() - quality.quality_per_second(clipped).mean()
    assert gap > 0.15


def test_a_quiet_recording_lowers_q():
    clean = _speech(10.0)
    quiet = clean * 0.03
    gap = quality.quality_per_second(clean).mean() - quality.quality_per_second(quiet).mean()
    assert gap > 0.15


def test_a_pause_is_not_a_bad_line():
    """q must stay up during a silence gap, or the band fires on every pause."""
    x = np.concatenate([_speech(4.0), np.zeros(4 * SR), _speech(4.0)])
    q = quality.quality_per_second(x)
    assert q.shape == (12,)
    assert q.min() > 0.55


def test_a_leading_silence_does_not_read_zero():
    """A call can open with an answer-phone greeting gap. That is not a bad line."""
    x = np.concatenate([np.zeros(6 * SR), _speech(10.0)])
    q = quality.quality_per_second(x)
    assert q.shape == (16,)
    # The first 6 s hold nothing to measure, so they carry the first measured
    # value. No second reads 0, and none falls under the band at 0.55.
    assert q[:6].min() > 0.55, f"opening silence reads {q[:6].min():.3f}"
    assert q.min() > 0.55
    assert np.allclose(q[:6], q[6])

    assert quality.span_at(x, 0).carried
    assert not quality.span_at(x, 6).carried


def test_a_boundary_burst_does_not_poison_leading_silence_carry():
    """A faint burst at a second boundary is not the first measured second."""
    # Four silent seconds, a faint 0.1 s burst at the end of second 3, then clean
    # speech. The burst clears PEAK_LO but sits near the noise floor, so the
    # carry must skip it and copy the first real speech second (4) instead.
    burst = 0.002 * _tone(0.1)
    head = np.concatenate([np.zeros(int(2.9 * SR)), burst, np.zeros(int(0.9 * SR))])
    x = np.concatenate([head, _speech(10.0)])
    q = quality.quality_per_second(x)

    assert not quality._heard(quality.Span(22.1, 0.0, -58.8, 0.1))
    assert quality._heard(quality.Span(58.3, 0.0, -21.9, 0.182))
    assert q[:4].min() > 0.55, f"leading seconds read {q[:4].min():.3f}"
    assert np.allclose(q[:4], q[4])
    assert quality.span_at(x, 0).carried
    assert quality.span_at(x, 4).carried is False


def test_a_clip_that_is_silent_all_the_way_still_reads_zero():
    """Carrying a value needs a value to carry. Silence has none."""
    x = np.zeros(20 * SR)
    assert quality.quality_per_second(x).max() == 0.0
    assert quality.span_at(x, 5).carried is False


def test_q_is_computed_only_in_quality():
    """2.2 and 3.3 read q. They must not make their own."""
    folder = pathlib.Path(quality.__file__).parent
    for path in folder.glob("*.py"):
        if path.name == "quality.py":
            continue
        text = path.read_text(encoding="utf-8")
        assert "def quality_per_second" not in text
        assert "def score(" not in text


# --- 1.3 exit test: clean against degraded audio ---------------------------

def _degrade(x, kind, rng):
    if kind == "noise":
        rms = float(np.sqrt(np.mean(x * x)))
        return x + 0.25 * rms * rng.standard_normal(x.size)
    if kind == "clipped":
        # A hot input gain: the peaks run 4x past full scale and are cut flat.
        gain = 4.0 / float(np.abs(x).max())
        return np.clip(x * gain, -1.0, 1.0)
    if kind == "quiet":
        return x * 0.03
    return x


@pytest.mark.skipif(not CLIP.exists(), reason="the 60 s labelled clip is not here")
def test_exit_q_separates_clean_from_degraded():
    x, sr = audio.read_mono(str(CLIP))
    x = audio.band_limit(audio.resample(x, sr))
    rng = np.random.default_rng(0)

    clean = float(quality.quality_per_second(x).mean())
    print(f"\nclean clip q = {clean:.3f}")
    assert clean > 0.55, "the clean clip is the reference and must pass the band"

    for kind in ("noise", "clipped", "quiet"):
        bad = _degrade(x, kind, rng)
        q = float(quality.quality_per_second(bad).mean())
        print(f"{kind:8s} q = {q:.3f}   gap = {clean - q:.3f}")
        assert clean - q > 0.15, f"{kind} is not separated from clean"
