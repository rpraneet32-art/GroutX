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

import argparse
import csv
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import joblib
import numpy as np

from . import audio, manifest
from .encoder import EMBED_DIM, ROOT, load as load_encoder

EMBED_DIR: Path = ROOT / "data" / "embeddings"
CALIBRATION_EMBEDDINGS_PATH: Path = ROOT / "models" / "calibration_embeddings.joblib"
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
    # A clip outside the repo keeps an absolute path, which holds a drive colon
    # on Windows. A colon is not allowed in a file name, so fold it to `_`.
    stem = stem.replace(":", "_")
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


def embedding_cache_entry(vectors: np.ndarray, audio_path: str | Path) -> dict:
    """Package one clip's vectors with audio metadata to detect changes."""
    info = Path(audio_path).stat()
    return {
        "vectors": np.asarray(vectors, dtype=np.float32),
        "size": int(info.st_size),
        "mtime_ns": int(info.st_mtime_ns),
    }


def save_calibration_embeddings(
    clips: dict[str, dict], layers: int,
    out: str | Path = CALIBRATION_EMBEDDINGS_PATH,
) -> Path:
    """Save calibration clip embeddings for reuse by A8 and A9."""
    target = Path(out)
    target.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {"layers": int(layers), "pipeline": EMBEDDING_PIPELINE, "clips": clips},
        target,
    )
    return target


def load_calibration_embeddings(
    path: str | Path | None, layers: int,
) -> dict[str, dict] | None:
    """Return cached clip entries when the file matches layers and pipeline."""
    if path is None:
        return None
    target = Path(path)
    if not target.is_file():
        return None
    try:
        got = joblib.load(target)
    except Exception:
        return None
    if not isinstance(got, dict):
        return None
    if got.get("layers") != layers or got.get("pipeline") != EMBEDDING_PIPELINE:
        return None
    clips = got.get("clips")
    return clips if isinstance(clips, dict) else None


def cached_embedding(
    name: str, audio_path: str | Path, layers: int,
    clips: dict[str, dict] | None,
) -> Embedding | None:
    """Return one cached embedding, or None if it is missing or stale."""
    if not clips:
        return None
    entry = clips.get(name)
    if not isinstance(entry, dict):
        return None
    vectors = entry.get("vectors")
    if (not isinstance(vectors, np.ndarray) or vectors.ndim != 2
            or vectors.shape[1] != EMBED_DIM):
        return None
    path = Path(audio_path)
    try:
        info = path.stat()
    except OSError:
        return None
    if (entry.get("size") != int(info.st_size)
            or entry.get("mtime_ns") != int(info.st_mtime_ns)):
        return None
    return Embedding(
        path=clip_key(path),
        vectors=np.asarray(vectors, dtype=np.float32),
        hop_s=audio.HOP_S,
        pipeline=EMBEDDING_PIPELINE,
        encoder_layers=int(layers),
    )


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


# --- the dataset run: every clip of one frozen split ----------------------


@dataclass(frozen=True)
class RunReport:
    """What a whole-split run did. A clip it could not read never stops it."""

    saved: list[str]
    skipped: list[tuple[str, str]]  # (file name, why it was not saved)

    @property
    def done(self) -> int:
        return len(self.saved)

    @property
    def reasons(self) -> dict[str, int]:
        """How many clips were skipped for each reason."""
        counts: dict[str, int] = {}
        for _, reason in self.skipped:
            counts[reason] = counts.get(reason, 0) + 1
        return counts


def split_clips(split_path: str | Path) -> list[tuple[str, str]]:
    """The `(speaker_id, file_name)` of every row of a frozen split file."""
    with open(split_path, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or "file_name" not in reader.fieldnames:
            raise ValueError(f"{split_path}: needs a file_name column")
        return [
            ((row.get("speaker_id") or "").strip(), row["file_name"].strip())
            for row in reader
            if (row.get("file_name") or "").strip()
        ]


def locate_clips(
    names: Iterable[str],
    raw_dir: str | Path = manifest.RAW,
    manifest_path: str | Path = manifest.MANIFEST,
) -> dict[str, Path]:
    """Find the audio file of each clip name.

    The manifest gives the path of an external clip. A name the manifest does
    not hold, such as a role-play clip, is looked for by name under `raw_dir`.
    The answer maps a lower-case name to a path; a name with no file is absent.
    """
    wanted = {name.casefold() for name in names}
    found: dict[str, Path] = {}

    if Path(manifest_path).is_file():
        for row in manifest.read_manifest(manifest_path):
            name = Path(row.path).name.casefold()
            if name in wanted and name not in found:
                path = Path(row.path)
                found[name] = path if path.is_absolute() else ROOT / path

    left = wanted - set(found)
    if left and Path(raw_dir).is_dir():
        for folder, _subfolders, files in os.walk(raw_dir):
            for name in files:
                key = name.casefold()
                if key in left:
                    found[key] = Path(folder) / name
                    left.discard(key)
            if not left:
                break
    return found


def run_split(
    split_path: str | Path,
    out_dir: str | Path = EMBED_DIR,
    raw_dir: str | Path = manifest.RAW,
    manifest_path: str | Path = manifest.MANIFEST,
    encoder=None,
    layers: int | None = None,
    limit: int | None = None,
) -> RunReport:
    """Embed every clip that one frozen split names, one file per clip.

    The encoder is loaded once. A clip with no audio, or one that raises, goes
    into `skipped` with its reason and the run goes on. `limit` stops after
    that many clips are saved, which is the trial run on a small folder.
    """
    clips = split_clips(split_path)
    where = locate_clips([name for _, name in clips], raw_dir=raw_dir, manifest_path=manifest_path)
    enc = encoder  # loaded on the first clip it can read, not before

    saved: list[str] = []
    skipped: list[tuple[str, str]] = []
    for _speaker, name in clips:
        path = where.get(name.casefold())
        if path is None or not path.is_file():
            skipped.append((name, "no audio file"))
            continue
        if enc is None:
            enc = load_encoder(layers)
        try:
            save(embed_dataset_clip(path, layers=layers, encoder=enc), out_dir=out_dir)
        except Exception as exc:  # one bad clip must not stop a 4,240-clip run
            skipped.append((name, f"{type(exc).__name__}: {exc}"))
            continue
        saved.append(name)
        if limit is not None and len(saved) >= limit:
            break
    return RunReport(saved=saved, skipped=skipped)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m groutx.embed")
    parser.add_argument("--split", default=str(ROOT / "data" / "splits" / "train.csv"),
                        help="the frozen split to embed (default: train)")
    parser.add_argument("--out", default=str(EMBED_DIR), help=f"the folder to write (default {EMBED_DIR})")
    parser.add_argument("--raw", default=str(manifest.RAW), help=f"the download folder (default {manifest.RAW})")
    parser.add_argument("--limit", type=int, default=None, help="save at most this many clips")
    args = parser.parse_args(argv)

    report = run_split(args.split, out_dir=args.out, raw_dir=args.raw, limit=args.limit)
    print(f"clips saved: {report.done}")
    for reason, count in sorted(report.reasons.items()):
        print(f"clips skipped ({reason}): {count}")
    for name, reason in report.skipped[:5]:
        print(f"  {name}: {reason}")
    if len(report.skipped) > 5:
        print(f"  ... and {len(report.skipped) - 5} more")
    return 0 if report.done else 1


if __name__ == "__main__":
    raise SystemExit(main())
