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
import sys
from dataclasses import dataclass
from fractions import Fraction

import numpy as np
import soundfile as sf
from scipy.signal import butter, resample_poly, sosfiltfilt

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
    return resample_poly(x, ratio.numerator, ratio.denominator)


# --- 3. G.711 mu-law round trip ------------------------------------------


def mulaw_round_trip(x: np.ndarray, mu: int = MU) -> np.ndarray:
    """Encode to 8-bit G.711 mu-law and decode again, exactly as ITU G.711 says.

    Sign bit, 3 exponent bits, 4 mantissa bits. This is the lossy part of a
    phone line, and it is applied on purpose: the model must hear what the venue
    phone hears, not a studio file.
    """
    bias, ceiling = 0x84, 32635
    x = repair_clip(x)

    # --- encode ---
    s = np.round(x * 32768.0).astype(np.int32)
    sign = (s < 0).astype(np.int32) << 7
    # mag sits in 132..32767, so the exponent is 0..7 and needs no clip.
    mag = np.minimum(np.abs(s), ceiling) + bias
    exponent = np.floor(np.log2(mag)).astype(np.int32) - 7
    mantissa = (mag >> (exponent + 3)) & 0x0F
    code = (~(sign | (exponent << 4) | mantissa)) & 0xFF

    # --- decode ---
    mu_code = (~code) & 0xFF
    d_sign = (mu_code & 0x80).astype(bool)
    d_exp = ((mu_code >> 4) & 0x07).astype(np.int32)
    d_man = (mu_code & 0x0F).astype(np.int32)
    decoded = (((d_man << 3) + bias) << d_exp) - bias
    decoded = np.where(d_sign, -decoded, decoded)
    return decoded / 32768.0  # at most 32124/32768, already inside the limit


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
    if x.size <= 3 * (2 * order + 1):
        return x.copy()  # shorter than the filter edge; leave it as it is
    sos = butter(order, [low / nyquist, high / nyquist], btype="band", output="sos")
    return sosfiltfilt(sos, x)


# --- 5. voice activity (1.2) ----------------------------------------------

FRAME_S: float = 0.025
FRAME_HOP_S: float = 0.010
FRAME_SAMPLES: int = int(FRAME_S * SAMPLE_RATE)  # 200
FRAME_HOP_SAMPLES: int = int(FRAME_HOP_S * SAMPLE_RATE)  # 80
SILENCE_DB: float = -65.0  # a frame quieter than this is never speech
REL_DB: float = 0.15  # threshold sits this far between the floor and the peak
FLAT_DB: float = 6.0  # a clip with less spread than this has no pause to find
LOW_VOICED: float = 0.20  # under this, a window is low audibility
_EPS: float = 1e-12


def frame_db(x: np.ndarray) -> np.ndarray:
    """Energy of each 25 ms frame in dB. One number per frame."""
    frames = windows(x, hop=FRAME_HOP_SAMPLES, window=FRAME_SAMPLES)
    if frames.shape[0] == 0:
        return np.zeros(0)
    power = np.mean(frames * frames, axis=1)
    return 10.0 * np.log10(np.maximum(power, _EPS))


def voiced_marks(x: np.ndarray) -> np.ndarray:
    """True for each frame that holds speech. Energy only, no model.

    The threshold is a share of the way from the quietest frames to the
    loudest, so one clip needs no fixed setting. `SILENCE_DB` then stops a
    quiet recording from being called voiced: if the whole clip is under
    -65 dB, nothing is speech. That is the low-audibility case.

    The seat sits close to the floor on purpose. Speech on a phone line drops
    well below its own peak, and a high seat throws those weak frames away.
    The 60 s hand-labelled clip fixed the value: see `clips/`.

    A steady level has no pause to find, so when the floor and the peak are
    closer than `FLAT_DB`, only the -60 dB gate decides. A tone is voiced to
    the end, and zeros are never voiced.
    """
    db = frame_db(x)
    if db.size == 0:
        return np.zeros(0, dtype=bool)
    floor = float(np.percentile(db, 10))
    peak = float(np.percentile(db, 95))
    if peak - floor < FLAT_DB:
        threshold = SILENCE_DB
    else:
        threshold = max(SILENCE_DB, floor + REL_DB * (peak - floor))
    return db >= threshold


def voiced_per_second(x: np.ndarray, sr: int = SAMPLE_RATE) -> np.ndarray:
    """The share of frames in each second that are voiced, in [0, 1].

    A 180 s clip gives 180 numbers. A second with no frames at all reads 0.
    """
    marks = voiced_marks(x)
    if marks.size == 0 or len(x) == 0:
        return np.zeros(0)
    n_seconds = -(-len(x) // sr)
    bucket = (np.arange(marks.size) * FRAME_HOP_SAMPLES) // sr
    total = np.bincount(bucket, minlength=n_seconds)
    voiced = np.bincount(bucket, weights=marks.astype(float), minlength=n_seconds)
    return np.divide(voiced, total, out=np.zeros(n_seconds), where=total > 0)


def voiced_per_window(frac: np.ndarray, span: int = int(WINDOW_S)) -> np.ndarray:
    """Mean the per-second shares over each 4 s window. 180 s -> 177 values."""
    if frac.size < span:
        return np.zeros(0)
    return np.convolve(frac, np.ones(span), mode="valid") / span


def low_audibility(frac: np.ndarray, threshold: float = LOW_VOICED) -> np.ndarray:
    """True where a window is under 20 % voiced. That is low audibility, not calm."""
    return np.asarray(frac) < threshold


# --- 6. ingest and window -------------------------------------------------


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
    voiced_s: np.ndarray  # one share per second, in [0, 1]
    voiced_w: np.ndarray  # the same share, averaged over each 4 s window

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
    x = telephony_signal(path, sr_target)
    w = windows(x)
    frac = voiced_per_second(x, sr_target)
    return Ingested(
        path=path,
        sample_rate=sr_target,
        channels=1,
        duration_s=len(x) / sr_target,
        n_windows=len(w),
        n_samples=len(x),
        windows=w,
        voiced_s=frac,
        voiced_w=voiced_per_window(frac),
    )


def telephony_signal(path: str, sr_target: int = SAMPLE_RATE) -> np.ndarray:
    """Read a clip and apply the shared mono, resample and phone-line pipeline."""
    x, sr_in = read_mono(path)
    x = resample(x, sr_in, sr_target)
    x = mulaw_round_trip(x)
    return repair_clip(band_limit(x, sr_target))  # the one clean-up of the chain


# --- 7. retention (1.4) ----------------------------------------------------

RETENTION_S: int = 30  # the longest span any module may look back on
RETENTION_SAMPLES: int = RETENTION_S * SAMPLE_RATE  # 240 000


class Retention:
    """The only audio kept in memory: the last 30 s, and never more.

    A call runs for minutes, so the buffer must not grow with it. `push` drops
    the oldest samples when the ring is full, so the length stops at 30 s.

    Nothing here touches the disk. `clear` overwrites every sample with zero
    before it drops the length, so a finished call leaves nothing behind, not
    even in the buffer's own memory.
    """

    def __init__(self, seconds: int = RETENTION_S, sr: int = SAMPLE_RATE) -> None:
        if seconds <= 0:
            raise ValueError("the ring must hold at least one second")
        self.sample_rate = int(sr)
        self.capacity = int(seconds) * self.sample_rate
        self._buf = np.zeros(self.capacity, dtype=np.float32)
        self._start = 0  # where the oldest sample sits
        self._size = 0  # how many samples are held

    # --- what is held ---

    @property
    def n_samples(self) -> int:
        return self._size

    @property
    def seconds(self) -> float:
        return self._size / self.sample_rate

    @property
    def is_empty(self) -> bool:
        return self._size == 0

    def __len__(self) -> int:
        return self._size

    # --- write ---

    def push(self, frame: np.ndarray) -> None:
        """Add samples. The oldest fall off the front, so the length never grows."""
        x = np.asarray(frame, dtype=np.float32).ravel()
        if x.size == 0:
            return
        if x.size >= self.capacity:
            # A single push longer than the whole ring: keep the newest 30 s.
            self._buf[:] = x[-self.capacity :]
            self._start = 0
            self._size = self.capacity
            return

        free = self.capacity - self._size
        drop = max(0, x.size - free)
        if drop:
            self._start = (self._start + drop) % self.capacity
            self._size -= drop

        head = (self._start + self._size) % self.capacity
        first = min(x.size, self.capacity - head)
        self._buf[head : head + first] = x[:first]
        if first < x.size:
            self._buf[: x.size - first] = x[first:]
        self._size += x.size

    # --- read ---

    def read(self, seconds: float | None = None) -> np.ndarray:
        """A copy of the newest `seconds`, oldest first. Default: all of it."""
        size = self._size
        if seconds is not None:
            size = min(size, int(seconds * self.sample_rate))
        if size == 0:
            return np.zeros(0, dtype=np.float32)

        end = (self._start + self._size) % self.capacity
        begin = (end - size) % self.capacity
        out = np.empty(size, dtype=np.float32)
        first = min(size, self.capacity - begin)
        out[:first] = self._buf[begin : begin + first]
        if first < size:
            out[first:] = self._buf[: size - first]
        return out

    def window(self, seconds: float = WINDOW_S) -> np.ndarray:
        """The newest 4 s, for one model call. Empty until 4 s have arrived."""
        need = int(seconds * self.sample_rate)
        x = self.read(seconds)
        return x if x.size >= need else np.zeros(0, dtype=np.float32)

    # --- delete ---

    def clear(self) -> None:
        """Delete the call: zero every sample, then forget where they were."""
        self._buf.fill(0.0)
        self._start = 0
        self._size = 0


# --- 8. command line -------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    """Print one JSON line. `--voiced` adds the per-second shares, for 1.2."""
    args = list(sys.argv[1:] if argv is None else argv)
    show_voiced = "--voiced" in args
    args = [a for a in args if a != "--voiced"]
    if len(args) != 1 or args[0] in ("-h", "--help"):
        print("usage: python -m groutx.audio CLIP.wav [--voiced]", file=sys.stderr)
        return 2

    clip = ingest(args[0])
    if clip.n_windows == 0:
        print("file is shorter than one 4 s window", file=sys.stderr)
        return 1
    print(json.dumps(clip.as_summary()))
    if show_voiced:
        print(json.dumps([round(float(v), 2) for v in clip.voiced_s]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
