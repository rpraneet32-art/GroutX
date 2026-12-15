"""Work unit 2.1: the frozen encoder. One 4 s window in, one fixed vector out.

The model is XLS-R 300M (`facebook/wav2vec2-xls-r-300m`), read from the folder
`models/xlsr/` with the network off. The weights are copied there once, so the
cache is not needed at the venue. We never train the model: every weight is
frozen, and the only thing we take is the mean of its last hidden state over
time. A 4 s window becomes 1024 numbers, then the vector is scaled to length 1,
so two windows can be compared by a dot product.

What this file does NOT do:

- it does not read `q`. `q` comes from 1.3 and belongs to 2.2.
- it does not decide a state, a band, or an action. It turns sound into numbers.
- it does not keep the model for longer than the process lives, and it writes
  nothing to disk.

Cost, measured on the laptop CPU (8 threads, warm):

    layers   4 s window   1 s window
    1         248 ms       65 ms
    2         296 ms       82 ms
    4         343 ms      104 ms
    6         414 ms      125 ms
    8         455 ms      166 ms
    12        577 ms      205 ms
    16        685 ms      285 ms
    24 (all)  928 ms      407 ms

The plan's exit test is "one window to a fixed vector in under 100 ms on CPU".
That number is not reachable for a 4 s window on this machine, at any layer
count: the convolution stack alone takes about 200 ms for 4 s. The nearest true
statement is this: the full model needs about 0.93 s per 4 s window, so it keeps
up with the 1 Hz row only with no head room, and 2 layers need 0.30 s, so they
keep up with about 3x head room.

Decision needed (2.2/2.3): which layer count to ship, measured by the
calibration CCC/UAR, not by speed alone.

    python -m groutx.encoder CLIP.wav      # one vector, and the timing table
    python -m groutx.encoder --bench       # the table only
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

from .audio import SAMPLE_RATE, WINDOW_S, read_mono, resample

# --- the numbers ----------------------------------------------------------

ROOT: Path = Path(__file__).resolve().parent.parent
MODEL_ID: str = "facebook/wav2vec2-xls-r-300m"
MODEL_DIR: Path = ROOT / "models" / "xlsr"
# The files a model folder needs. One list, used here and by the setup script.
MODEL_FILES: tuple[str, ...] = (
    "config.json",
    "preprocessor_config.json",
    "*.safetensors",
    "pytorch_model.bin",
)
WEIGHT_FILES: tuple[str, ...] = ("*.safetensors", "pytorch_model.bin")
ENCODER_SR: int = 16_000  # XLS-R was trained at 16 kHz, so we upsample from 8
EMBED_DIM: int = 1024  # XLS-R 300M hidden size; checked against the config
BUDGET_MS: float = 100.0  # the plan's target for one 4 s window
NORM_EPS: float = 1e-7  # under this the signal is flat and we must not divide


class Encoder:
    """The frozen XLS-R stack, wrapped in one method that returns a vector.

    `layers` keeps only the first N transformer layers. Fewer layers cost less
    and are less accurate; 2.3 (calibrate) is where the difference is measured.
    """

    def __init__(
        self,
        layers: int | None = None,
        threads: int | None = None,
        model_dir: str | Path | None = None,
        batch_size: int = 8,
    ) -> None:
        import torch
        from transformers import Wav2Vec2Model
        from transformers.utils import logging as hf_logging

        hf_logging.set_verbosity_error()
        self._torch = torch
        self.model_dir = Path(model_dir) if model_dir is not None else MODEL_DIR
        torch.set_num_threads(threads or min(8, os.cpu_count() or 1))

        if not (self.model_dir / "config.json").is_file():
            raise RuntimeError(
                f"{MODEL_ID} weights are not in {self.model_dir}. The demo must "
                f"run with the network off, so copy config.json, "
                f"preprocessor_config.json and the weight file into "
                f"models/xlsr/ before the venue."
            )
        try:
            model = Wav2Vec2Model.from_pretrained(
                str(self.model_dir), local_files_only=True
            )
        except (OSError, ValueError) as exc:
            raise RuntimeError(
                f"{MODEL_ID} weights in {self.model_dir} could not be read. The "
                f"demo must run with the network off, so check models/xlsr/ "
                f"before the venue."
            ) from exc

        model.eval()
        if layers is not None:
            kept = list(model.encoder.layers)
            if not 1 <= layers <= len(kept):
                raise ValueError(f"layers must be 1..{len(kept)}, got {layers}")
            model.encoder.layers = torch.nn.ModuleList(kept[:layers])
        for param in model.parameters():
            param.requires_grad_(False)

        if batch_size < 1:
            raise ValueError(f"batch_size must be at least 1, got {batch_size}")
        self.model = model
        self.layers = len(model.encoder.layers)
        self.batch_size = batch_size
        self.embed_dim = int(model.config.hidden_size)
        if self.embed_dim != EMBED_DIM:
            raise RuntimeError(f"expected {EMBED_DIM} hidden units, got {self.embed_dim}")
        # One warm call, so the first real window is not the slow one.
        self.encode(np.zeros(int(WINDOW_S * SAMPLE_RATE), dtype=np.float32))

    # --- one window ---

    def encode(self, window: np.ndarray, sr: int = SAMPLE_RATE) -> np.ndarray:
        """One window of audio in, one unit-length float32 vector out."""
        x = np.asarray(window, dtype=np.float64).ravel()
        if x.size == 0:
            raise ValueError("empty window: there is nothing to encode")
        x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        if sr != ENCODER_SR:
            x = resample(x, sr, ENCODER_SR)
        # XLS-R expects zero mean and unit variance per sequence. The feature
        # extractor did this at training time, so we do the same here.
        x = (x - x.mean()) / np.sqrt(x.var() + NORM_EPS)

        tensor = self._torch.from_numpy(x.astype(np.float32))[None, :]
        with self._torch.inference_mode():
            hidden = self.model(tensor).last_hidden_state.mean(dim=1)[0]
            vector = hidden / hidden.norm().clamp_min(1e-8)
        return vector.numpy().astype(np.float32)

    def encode_many(self, batch: np.ndarray, sr: int = SAMPLE_RATE) -> np.ndarray:
        """One vector per row of `batch`. Rows are windows of the same length."""
        rows = np.asarray(batch)
        if rows.ndim != 2:
            raise ValueError(f"expected one window per row, got shape {rows.shape}")
        if rows.shape[0] == 0:
            return np.zeros((0, self.embed_dim), dtype=np.float32)
        x = np.asarray(rows, dtype=np.float64)
        if x.shape[1] == 0:
            raise ValueError("empty window: there is nothing to encode")
        x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        if sr != ENCODER_SR:
            x = np.stack([resample(row, sr, ENCODER_SR) for row in x])
        x = (x - x.mean(axis=1, keepdims=True)) / np.sqrt(
            x.var(axis=1, keepdims=True) + NORM_EPS
        )
        tensor = self._torch.from_numpy(x.astype(np.float32))
        parts = []
        with self._torch.inference_mode():
            for start in range(0, tensor.shape[0], self.batch_size):
                chunk = tensor[start : start + self.batch_size]
                hidden = self.model(chunk).last_hidden_state.mean(dim=1)
                vectors = hidden / hidden.norm(dim=1, keepdim=True).clamp_min(1e-8)
                parts.append(vectors.numpy().astype(np.float32))
        return np.concatenate(parts, axis=0)

    # --- cost ---

    def benchmark(self, n: int = 5, seconds: float = WINDOW_S) -> dict[str, float]:
        """Time `n` warm passes over one window. The slowest is dropped."""
        probe = np.zeros(int(seconds * SAMPLE_RATE), dtype=np.float32)
        self.encode(probe)
        times: list[float] = []
        for _ in range(n):
            start = time.perf_counter()
            self.encode(probe)
            times.append((time.perf_counter() - start) * 1000.0)
        times.sort()
        return {
            "seconds": seconds,
            "layers": self.layers,
            "n": n,
            "min_ms": round(times[0], 1),
            "median_ms": round(times[len(times) // 2], 1),
            "budget_ms": BUDGET_MS,
            "within_budget": times[len(times) // 2] < BUDGET_MS,
        }


_shared: dict[int | None, Encoder] = {}


def load(layers: int | None = None) -> Encoder:
    """The one encoder for this process. Loading takes about 1.2 s."""
    if layers not in _shared:
        _shared[layers] = Encoder(layers=layers)
    return _shared[layers]


def main(argv: list[str] | None = None) -> int:
    """Print the timing table, and one vector when a clip is given."""
    args = list(sys.argv[1:] if argv is None else argv)
    if "-h" in args or "--help" in args:
        print("usage: python -m groutx.encoder [CLIP.wav | --bench] [--layers N]", file=sys.stderr)
        return 2

    layers = None
    if "--layers" in args:
        at = args.index("--layers")
        if at + 1 >= len(args):
            print("--layers needs a number", file=sys.stderr)
            return 2
        layers = int(args[at + 1])
        del args[at : at + 2]

    bench_only = "--bench" in args
    paths = [a for a in args if not a.startswith("-")]
    if not bench_only and not paths:
        print("usage: python -m groutx.encoder [CLIP.wav | --bench] [--layers N]", file=sys.stderr)
        return 2

    enc = load(layers)
    print(json.dumps(enc.benchmark()))
    if paths:
        x, sr = read_mono(paths[0])
        x = resample(x, sr)
        if x.size < int(WINDOW_S * SAMPLE_RATE):
            print("file is shorter than one 4 s window", file=sys.stderr)
            return 1
        vector = enc.encode(x[: int(WINDOW_S * SAMPLE_RATE)])
        print(
            json.dumps(
                {
                    "path": paths[0],
                    "shape": list(vector.shape),
                    "norm": round(float(np.linalg.norm(vector)), 4),
                    "first4": [round(float(v), 4) for v in vector[:4]],
                }
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
