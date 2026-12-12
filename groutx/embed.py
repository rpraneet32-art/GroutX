"""Work unit A6: one embedding per window, saved with a stable key.

A call of 180 s becomes 177 vectors, not one average. Every vector keeps its
window number, so 2.2 can line a vector up with a second of audio and with the
labels from C4. This is the part of A6 that needs no dataset: it turns one clip
into one file, and a test runs it on `clips/vad_60s.wav`.

The key is `<path>#w<number>`, for example `clips/vad_60s.wav#w0000`. The path
is relative to the repo when the clip is inside it, so the key does not change
between machines. Window numbers start at 0 and use four digits.

    from groutx.embed import embed_clip, save
    emb = embed_clip("clips/vad_60s.wav")
    save(emb)  # data/embeddings/clips__vad_60s.npz

The full dataset run waits for C2. Nothing here downloads audio or reads labels.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import audio
from .encoder import EMBED_DIM, ROOT, load as load_encoder

EMBED_DIR: Path = ROOT / "data" / "embeddings"
KEY_SEP: str = "#w"


def clip_key(path: str | Path) -> str:
    """The stable name of a clip: relative to the repo when it is inside it."""
    p = Path(path).resolve()
    try:
        return p.relative_to(ROOT).as_posix()
    except ValueError:
        return p.as_posix()


@dataclass(frozen=True)
class Embedding:
    """All windows of one clip, plus the key of each row."""

    path: str
    vectors: np.ndarray  # (n_windows, EMBED_DIM), float32, each row unit length
    window_s: float = audio.WINDOW_S
    hop_s: float = audio.HOP_S

    def __len__(self) -> int:
        return int(self.vectors.shape[0])

    def key(self, i: int) -> str:
        """The key of window `i`: the clip path and the window number."""
        return f"{self.path}{KEY_SEP}{i:04d}"

    def keys(self) -> list[str]:
        return [self.key(i) for i in range(len(self))]

    def as_dict(self) -> dict[str, np.ndarray]:
        """Key to vector, in window order."""
        return dict(zip(self.keys(), self.vectors))


def embed_windows(
    windows: np.ndarray, layers: int | None = None, encoder=None
) -> np.ndarray:
    """One vector per row of a window array. Empty in, empty out."""
    rows = np.asarray(windows)
    if rows.ndim != 2:
        raise ValueError(f"expected one window per row, got shape {rows.shape}")
    if rows.shape[0] == 0:
        return np.zeros((0, EMBED_DIM), dtype=np.float32)
    enc = encoder if encoder is not None else load_encoder(layers)
    return enc.encode_many(rows, sr=audio.SAMPLE_RATE)


def embed_clip(path: str | Path, layers: int | None = None, encoder=None) -> Embedding:
    """Read one clip, cut it into windows and embed every window."""
    clip = audio.ingest(str(path))
    return Embedding(
        path=clip_key(path),
        vectors=embed_windows(clip.windows, layers=layers, encoder=encoder),
        window_s=audio.WINDOW_S,
        hop_s=audio.HOP_S,
    )


def file_for(emb: Embedding, out_dir: str | Path = EMBED_DIR) -> Path:
    """Where a clip is saved: its key with `/` changed to `__`, as `.npz`."""
    stem = Path(emb.path).with_suffix("").as_posix().replace("/", "__")
    return Path(out_dir) / f"{stem}.npz"


def save(emb: Embedding, out_dir: str | Path = EMBED_DIR) -> Path:
    """Write one file per clip. Returns the path that was written."""
    target = file_for(emb, out_dir)
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        target,
        vectors=emb.vectors.astype(np.float32),
        path=np.array(emb.path),
        window_s=np.array(emb.window_s),
        hop_s=np.array(emb.hop_s),
    )
    return target


def load(path: str | Path) -> Embedding:
    """Read back one saved clip."""
    with np.load(Path(path), allow_pickle=False) as data:
        return Embedding(
            path=str(data["path"]),
            vectors=np.asarray(data["vectors"], dtype=np.float32),
            window_s=float(data["window_s"]),
            hop_s=float(data["hop_s"]),
        )


def save_clip(
    path: str | Path,
    layers: int | None = None,
    out_dir: str | Path = EMBED_DIR,
    encoder=None,
) -> Path:
    """Embed one clip and save it. The one call the dataset run will make."""
    return save(embed_clip(path, layers=layers, encoder=encoder), out_dir=out_dir)
