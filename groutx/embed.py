"""Work unit A6: one embedding per window, saved with a stable key.

A call of 180 s becomes 177 vectors, not one average. Every vector keeps its
window number, so 2.2 can line a vector up with a second of audio and with the
labels from C4. This is the part of A6 that needs no dataset: it turns one clip
into one file, and a test runs it on `clips/vad_60s.wav`.

The dataset writer uses one padded or center-cropped vector for clips up to
five seconds, and one vector per sliding window for longer recordings. The key
is `<path>#w<number>`, for example `clips/vad_60s.wav#w0000`. The path is
relative to the repo when the clip is inside it. Window numbers start at 0.

    from groutx.embed import save_clip
    save_clip("clips/vad_60s.wav")  # data/embeddings/clips__vad_60s.npz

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
ACTED_CLIP_MAX_S: float = 5.0
EMBEDDING_PIPELINE: str = "a6-acted-pad-center-roleplay-window-v1"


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
    pipeline: str = "sliding-windows-v1"
    encoder_layers: int | None = None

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


def embed_dataset_clip(
    path: str | Path, layers: int | None = None, encoder=None
) -> Embedding:
    """Embed one dataset clip using A6's acted and role-play window rules."""
    signal = audio.telephony_signal(str(path))
    if len(signal) <= ACTED_CLIP_MAX_S * audio.SAMPLE_RATE:
        if len(signal) < audio.WINDOW_SAMPLES:
            window = np.pad(
                signal, (0, audio.WINDOW_SAMPLES - len(signal)), mode="constant"
            )
        else:
            start = (len(signal) - audio.WINDOW_SAMPLES) // 2
            window = signal[start : start + audio.WINDOW_SAMPLES]
        windows = np.asarray(window, dtype=np.float32)[None, :]
    else:
        windows = audio.windows(signal)
    enc = encoder if encoder is not None else load_encoder(layers)
    actual_layers = getattr(enc, "layers", layers)
    return Embedding(
        path=clip_key(path),
        vectors=embed_windows(windows, encoder=enc),
        window_s=audio.WINDOW_S,
        hop_s=audio.HOP_S,
        pipeline=EMBEDDING_PIPELINE,
        encoder_layers=int(actual_layers) if actual_layers is not None else None,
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
        pipeline=np.array(emb.pipeline),
        encoder_layers=np.array(
            emb.encoder_layers if emb.encoder_layers is not None else -1
        ),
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
            pipeline=str(data["pipeline"]) if "pipeline" in data else "sliding-windows-v1",
            encoder_layers=(
                int(data["encoder_layers"])
                if "encoder_layers" in data and int(data["encoder_layers"]) >= 0
                else None
            ),
        )


def save_clip(
    path: str | Path,
    layers: int | None = None,
    out_dir: str | Path = EMBED_DIR,
    encoder=None,
) -> Path:
    """Embed one clip and save it. The one call the dataset run will make."""
    return save(embed_dataset_clip(path, layers=layers, encoder=encoder), out_dir=out_dir)


def artifact_provenance(paths) -> tuple[str, int]:
    """The pipeline and layer count recorded by saved A6 files.

    All files must agree. A7 uses this instead of a caller's claim.
    """
    found: set[tuple[str, int]] = set()
    for path in paths:
        with np.load(Path(path), allow_pickle=False) as data:
            if "pipeline" not in data:
                raise ValueError(f"{path} does not record its embedding pipeline")
            if "encoder_layers" not in data:
                raise ValueError(f"{path} does not record its encoder layer count")
            pipeline = str(data["pipeline"])
            layers = int(data["encoder_layers"])
        if pipeline != EMBEDDING_PIPELINE:
            raise ValueError(f"{path} uses an unsupported pipeline: {pipeline}")
        if layers < 1:
            raise ValueError(f"{path} does not record a positive encoder layer count")
        found.add((pipeline, layers))
    if not found:
        raise ValueError("no embedding artifacts given, so provenance is unknown")
    if len(found) > 1:
        raise ValueError("embedding artifacts use different pipelines or layer counts")
    return found.pop()
