"""Telephony ingest: any wav or the microphone becomes 8 kHz mono windows.

The pipeline, in this order:

    read -> mono -> resample to 8 kHz -> G.711 mu-law round trip
         -> 300-3400 Hz band filter -> 4 s windows on a 1 s hop

    python -m groutx.audio clip.wav

prints one line of JSON: the sample rate, the duration and the window count.
For a 180 s file the count is 177, because 1 + (180 - 4) = 177. The count is
arithmetic, not opinion.

Nothing here writes a row, a band or a score. It reads audio and cuts windows.
"""

from __future__ import annotations

import json
import math
import sys
from dataclasses import dataclass
from fractions import Fraction

import numpy as np
import soundfile as sf
from scipy.signal import butter, resample_poly, sosfilt, sosfiltfilt

# --- The numbers the project fixed ---------------------------------------

SAMPLE_RATE: int = 8_000
WINDOW_S: float = 4.0
HOP_S: float = 1.0
WINDOW_SAMPLES: int = int(WINDOW_S * SAMPLE_RATE)  # 32 000
HOP_SAMPLES: int = int(HOP_S * SAMPLE_RATE)  # 8 000
BAND_HZ: tuple[float, float] = (300.0, 3_400.0)  # G.711 line band
MU: int = 255  # G.711 mu-law companding factor


# --- 1. read --------------------------------------------------------------


def read_mono(path: str) -> tuple[np.ndarray, int]:
    """Read a wav file and return float64 mono samples in [-1, 1], plus its rate.

    Mono means one channel. A stereo file is averaged, not truncated, so the
    agent's voice and the borrower's voice both count.
    """
    data, sr = sf.read(path, dtype="float64", always_2d=True)
    if data.shape[1] == 0:
        raise ValueError(f"{path}: no channels")
    x = data.mean(axis=1) if data.shape[1] > 1 else data[:, 0]
    return repair_clip(x), int(sr)


def repair_clip(x: np.ndarray, limit: float = 1.0) -> np.ndarray:
    """Clamp to +-limit and replace NaN or inf with 0.

    A telephone file can carry a bad sample. One bad sample must not become a
    NaN in the row.
    """
    x = np.nan_to_num(np.asarray(x, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    return np.clip(x, -limit, limit)


# --- 2. resample ----------------------------------------------------------


def resample(x: np.ndarray, sr_in: int, sr_out: int = SAMPLE_RATE) -> np.ndarray:
    """Resample with a polyphase filter. Exact ratio, no drift."""
    if sr_in == sr_out or x.size == 0:
        return x.copy()
    ratio = Fraction(sr_out, sr_in)
    y = resample_poly(x, ratio.numerator, ratio.denominator)
    return repair_clip(y)


# --- 3. G.711 mu-law round trip ------------------------------------------


def mulaw_round_trip(x: np.ndarray, mu: int = MU) -> np.ndarray:
    """Encode to 8-bit G.711 mu-law and decode again, exactly as ITU G.711 says.

    Sign bit, 3 exponent bits, 4 mantissa bits. This is the lossy part of a
    phone line, and it is applied on purpose: the model must hear what the venue
    phone hears, not a studio file.
    """
    bias, clip = 0x84, 32635
    x = repair_clip(x)

    # --- encode ---
    s = np.round(x * 32768.0).astype(np.int32)
    sign = (s < 0).astype(np.int32) << 7
    mag = np.minimum(np.abs(s), clip) + bias
    exponent = np.clip(np.floor(np.log2(np.maximum(mag, 1))).astype(np.int32) - 7, 0, 7)
    mantissa = (mag >> (exponent + 3)) & 0x0F
    code = (~(sign | (exponent << 4) | mantissa)) & 0xFF

    # --- decode ---
    mu_code = (~code) & 0xFF
    d_sign = (mu_code & 0x80).astype(bool)
    d_exp = ((mu_code >> 4) & 0x07).astype(np.int32)
    d_man = (mu_code & 0x0F).astype(np.int32)
    decoded = (((d_man << 3) + bias) << d_exp) - bias
    decoded = np.where(d_sign, -decoded, decoded)
    return repair_clip(decoded / 32768.0)


# --- 4. band filter -------------------------------------------------------


def band_limit(
    x: np.ndarray,
    sr: int = SAMPLE_RATE,
    band: tuple[float, float] = BAND_HZ,
    order: int = 4,
) -> np.ndarray:
    """Keep 300-3400 Hz, drop the rest. That is the telephone band."""
    low, high = band
    nyquist = sr / 2.0
    if x.size == 0 or not (0.0 < low < high < nyquist):
        return x.copy()
    sos = butter(order, [low / nyquist, high / nyquist], btype="band", output="sos")
    padlen = min(3 * (2 * order + 1), max(0, x.size - 1))
    y = sosfiltfilt(sos, x, padlen=padlen) if padlen > 0 else sosfilt(sos, x)
    return repair_clip(y)


# --- 5. ingest and window -------------------------------------------------


@dataclass(frozen=True)
class Ingested:
    """One file, cleaned and cut. `windows` holds the audio, one per second."""

    path: str
    sample_rate: int
    channels: int
    duration_s: float
    n_windows: int
    n_samples: int
    windows: np.ndarray

    @property
    def shape(self) -> tuple[int, int]:
        return self.windows.shape

    def as_summary(self) -> dict[str, object]:
        return {
            "path": self.path,
            "sample_rate": self.sample_rate,
            "channels": self.channels,
            "duration_s": round(self.duration_s, 3),
            "n_samples": self.n_samples,
            "window_s": WINDOW_S,
            "hop_s": HOP_S,
            "n_windows": self.n_windows,
        }


def n_windows(n_samples: int, window: int = WINDOW_SAMPLES, hop: int = HOP_SAMPLES) -> int:
    """How many windows fit. 180 s -> 177. A file shorter than one window -> 0."""
    if n_samples < window:
        return 0
    return 1 + (n_samples - window) // hop


def windows(x: np.ndarray, hop: int = HOP_SAMPLES, window: int = WINDOW_SAMPLES) -> np.ndarray:
    """Cut into a (n_windows, window) array. Rows move forward by `hop`."""
    count = n_windows(len(x), window=window, hop=hop)
    if count == 0:
        return np.empty((0, window), dtype=np.float64)
    starts = np.arange(count) * hop
    index = starts[:, None] + np.arange(window)[None, :]
    return x[index]


def ingest(path: str, sr_target: int = SAMPLE_RATE) -> Ingested:
    """Read a file and return 8 kHz mono windows. The one function callers use."""
    x, sr_in = read_mono(path)
    x = resample(x, sr_in, sr_target)
    x = mulaw_round_trip(x)
    x = band_limit(x, sr_target)
    return Ingested(
        path=path,
        sample_rate=sr_target,
        channels=1,
        duration_s=len(x) / sr_target,
        n_windows=n_windows(len(x)),
        n_samples=len(x),
        windows=windows(x),
    )


# --- 6. command line ------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) != 1 or args[0] in ("-h", "--help"):
        print("usage: python -m groutx.audio CLIP.wav", file=sys.stderr)
        return 2

    clip = ingest(args[0])
    print(json.dumps(clip.as_summary()))
    if clip.n_windows == 0:
        print("file is shorter than one 4 s window", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
