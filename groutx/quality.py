"""Work unit 1.3: the audio quality score `q`, one number per second in [0, 1].

`q` is computed here and nowhere else. 2.2 (heads) writes it into the row and
3.3 (bands) reads it into `rho_Q`. Neither recomputes it. A change to how `q`
is made belongs in this file.

What `q` answers: can we trust what we hear on this line? It is not a measure
of distress and it is not a measure of how much speech there is.

Four things lower it:

- low SNR: speech sits close to the noise,
- clipping: the samples hit full scale and the waveform is cut,
- a low peak level: the speaker is far from the mic, or the gain is low,
- little voicing: there is nothing to hear.

Why the span is 30 s: `q` must not fall during a pause. A pause is not a bad
line. A short span would read a silent second as a broken line. Over 30 s the
quiet frames set the noise floor and the loud frames set the speech level, so
a pause only tells us where the noise is.

Known limits, do not hide them:

- Energy cannot tell a steady hiss from a steady tone. A steady signal of
  either kind has no quiet frames to compare against, so it scores 0. A real
  call has pauses. That is why the span is 30 s.
- A call that opens with a silence has nothing to measure yet. Those seconds
  take the first measured value and are marked `carried`: silence at the start
  is not a fault of the line. A clip that is silent all the way through has no
  measured second at all, so it stays at 0. Whoever watches the 15 s box in 3.3
  must still not start the box before the first voiced second.
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass

import numpy as np

from .audio import (
    FRAME_HOP_SAMPLES,
    SAMPLE_RATE,
    SILENCE_DB,
    frame_db,
    voiced_per_second,
)

SPAN_S: int = 30  # the rolling span, in seconds
FULL_SCALE: float = 0.99  # a sample at or over this is clipped
FLAT_DB: float = 6.0  # under this spread there is no noise floor to read

SNR_LO: float = 6.0  # SNR at or under this scores 0
SNR_HI: float = 26.0  # SNR at or over this scores 1
CLIP_LO: float = 0.001  # share of clipped samples that starts to cost
CLIP_HI: float = 0.02  # share of clipped samples that costs everything
PEAK_LO: float = -60.0  # a speech peak under this is too quiet
PEAK_HI: float = -40.0  # a speech peak over this is loud enough
VOICE_FLOOR: float = 0.7  # a span with no voiced frame still keeps this much


def _ramp(value: float, low: float, high: float) -> float:
    """0 at `low`, 1 at `high`, a straight line between, no overshoot."""
    return float(np.clip((value - low) / (high - low), 0.0, 1.0))


@dataclass(frozen=True)
class Span:
    """The four numbers one second is scored from."""

    snr_db: float
    clip_rate: float
    peak_db: float
    voiced: float
    carried: bool = False  # True: no speech yet, this is the first measured value

    @property
    def q(self) -> float:
        return score(self.snr_db, self.clip_rate, self.peak_db, self.voiced)

    def as_dict(self) -> dict[str, float | bool]:
        return {
            "snr_db": round(self.snr_db, 1),
            "clip_rate": round(self.clip_rate, 4),
            "peak_db": round(self.peak_db, 1),
            "voiced": round(self.voiced, 3),
            "q": round(self.q, 3),
            "carried": self.carried,
        }


def score(snr_db: float, clip_rate: float, peak_db: float, voiced: float) -> float:
    """Turn the four numbers into `q`. The one place the mapping lives."""
    q_snr = _ramp(snr_db, SNR_LO, SNR_HI)
    q_clip = 1.0 - _ramp(clip_rate, CLIP_LO, CLIP_HI)
    q_peak = _ramp(peak_db, PEAK_LO, PEAK_HI)
    q_voice = VOICE_FLOOR + (1.0 - VOICE_FLOOR) * float(np.clip(voiced, 0.0, 1.0))
    return float(np.clip(q_snr * q_clip * q_peak * q_voice, 0.0, 1.0))


def spans(x: np.ndarray, sr: int = SAMPLE_RATE) -> list[Span]:
    """The four numbers for every second of `x`, each read over 30 s."""
    x = np.asarray(x, dtype=float)
    if x.size == 0:
        return []
    db = frame_db(x)
    voiced = voiced_per_second(x, sr)
    clipped = np.abs(x) >= FULL_SCALE
    frames_per_sec = sr // FRAME_HOP_SAMPLES
    n_seconds = -(-x.size // sr)
    out: list[Span] = []

    for second in range(n_seconds):
        first_sec = max(0, second - SPAN_S + 1)
        span_db = db[first_sec * frames_per_sec : (second + 1) * frames_per_sec]
        span_audio = clipped[first_sec * sr : (second + 1) * sr]
        if span_db.size == 0:
            out.append(Span(0.0, 0.0, PEAK_LO, 0.0))
            continue

        floor = float(np.percentile(span_db, 10))
        peak = float(np.percentile(span_db, 95))
        # A steady level has no quiet frames, so there is no SNR to read.
        # We do not guess in its favour: an unknown line is not a clean line.
        snr = peak - floor if peak - floor >= FLAT_DB else 0.0

        rate = float(np.mean(span_audio)) if span_audio.size else 0.0
        share = float(voiced[first_sec : second + 1].mean()) if voiced.size else 0.0
        out.append(Span(snr, rate, peak, share))
    return _carry_leading_silence(out)


def _heard(s: Span) -> bool:
    """True when the span holds a signal loud enough to judge.

    A voicing share is not enough: one frame of speech at a second boundary
    does not make the second measurable, and its peak is still the noise floor.
    The peak is what tells us there is something to read. A low peak that only
    clears `PEAK_LO` can be a boundary burst near the noise floor; it must reach
    `PEAK_HI` (loud enough to hear) before we copy it over leading silence.
    """
    return s.peak_db >= PEAK_HI


def _carry_leading_silence(parts: list[Span]) -> list[Span]:
    """Give the silent seconds before the first speech the first measured value.

    At the start of a call there is nothing to measure, so the raw score is 0.
    That reads as a broken line, and it is not one. We do not guess in our
    favour either: we wait for the first second we can judge and copy it back.
    A clip with no such second (silent all the way) keeps its zeros.
    """
    first = next((i for i, s in enumerate(parts) if _heard(s)), None)
    if not first:
        return parts  # nothing audible at all, or audible from the first second
    heard = parts[first]
    for i in range(first):
        parts[i] = Span(
            heard.snr_db, heard.clip_rate, heard.peak_db, heard.voiced, carried=True
        )
    return parts


def span_at(x: np.ndarray, second: int, sr: int = SAMPLE_RATE) -> Span:
    """The four numbers for one second only."""
    all_spans = spans(x, sr)
    if not all_spans:
        return Span(0.0, 0.0, PEAK_LO, 0.0)
    return all_spans[min(max(second, 0), len(all_spans) - 1)]


def quality_per_second(x: np.ndarray, sr: int = SAMPLE_RATE) -> np.ndarray:
    """One `q` per second of `x`, in [0, 1]. A 180 s clip gives 180 values."""
    return np.array([s.q for s in spans(x, sr)])


def main(argv: list[str] | None = None) -> int:
    """Print the quality of one file: one JSON object, then one `q` per second."""
    argv = sys.argv[1:] if argv is None else argv
    if not argv:
        print("usage: python -m groutx.quality clip.wav", file=sys.stderr)
        return 2
    from .audio import ingest, read_mono, resample

    clip = ingest(argv[0])
    x, sr = read_mono(argv[0])
    x = resample(x, sr)

    parts = spans(x)
    q = np.array([s.q for s in parts])
    worst = int(np.argmin(q)) if q.size else 0
    summary = {
        "path": argv[0],
        "seconds": int(q.size),
        "q_mean": round(float(q.mean()), 3) if q.size else 0.0,
        "q_min": round(float(q.min()), 3) if q.size else 0.0,
        "q_min_at": worst,
        "worst": parts[worst].as_dict() if parts else {},
        "clip_windows": clip.n_windows,
    }
    print(json.dumps(summary))
    print(json.dumps([round(float(v), 3) for v in q]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
