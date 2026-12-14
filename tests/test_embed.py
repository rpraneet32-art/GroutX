"""Tests for groutx.embed (work unit A6, the one-clip part).

The dataset run waits for C2. This file proves the shape of the unit: one
clip in, one vector per window out, every vector with a key that holds the
clip path and the window number, and a file that reads back the same numbers.
"""

import numpy as np
import pytest
import soundfile as sf

import shutil
import tempfile
from pathlib import Path

from groutx import audio, embed, encoder

CLIP = encoder.ROOT / "clips" / "vad_60s.wav"
NO_MODEL = not (encoder.MODEL_DIR / "config.json").is_file()
NO_MODEL_REASON = (
    "no weights in models/xlsr/; run: python scripts/fetch_model.py "
    "(or --download when the cache is empty)"
)


@pytest.fixture(scope="module")
def emb():
    if NO_MODEL:
        pytest.skip(NO_MODEL_REASON)
    return embed.embed_clip(CLIP, layers=2)


def test_one_clip_gives_one_vector_per_window(emb):
    """60 s on a 4 s window and a 1 s hop is 57 windows, not one average."""
    assert len(emb) == 57
    assert len(emb) == audio.ingest(str(CLIP)).n_windows


def test_every_vector_has_the_model_shape_and_unit_length(emb):
    assert emb.vectors.shape == (57, encoder.EMBED_DIM)
    assert emb.vectors.dtype == np.float32
    assert np.isfinite(emb.vectors).all()
    norms = np.linalg.norm(emb.vectors, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-4)


def test_the_keys_name_the_clip_and_the_window_number(emb):
    keys = emb.keys()
    assert len(keys) == len(emb)
    assert len(set(keys)) == len(keys)
    assert keys[0] == "clips/vad_60s.wav#w0000"
    assert keys[-1] == "clips/vad_60s.wav#w0056"
    assert set(emb.as_dict()) == set(keys)


def test_a_saved_clip_reads_back_the_same_numbers(emb, tmp_path):
    written = embed.save(emb, out_dir=tmp_path)
    assert written.is_file()
    assert written.name == "clips__vad_60s.npz"

    back = embed.load(written)
    assert back.path == emb.path
    assert back.window_s == emb.window_s
    assert back.hop_s == emb.hop_s
    assert back.keys() == emb.keys()
    assert np.array_equal(back.vectors, emb.vectors)


def test_save_clip_writes_one_file(tmp_path):
    if NO_MODEL:
        pytest.skip(NO_MODEL_REASON)
    written = embed.save_clip(CLIP, layers=2, out_dir=tmp_path)
    assert written.is_file()
    assert len(embed.load(written)) == 57


def test_a_short_file_has_no_windows(tmp_path):
    """Under 4 s there is nothing to embed, and the answer is empty, not an error."""
    clip = tmp_path / "short.wav"
    sf.write(clip, np.zeros(int(2 * audio.SAMPLE_RATE)), audio.SAMPLE_RATE)
    got = embed.embed_clip(clip, layers=2)
    assert len(got) == 0
    assert got.vectors.shape == (0, encoder.EMBED_DIM)
    assert got.keys() == []


def test_a_path_outside_the_repo_keeps_its_full_name(tmp_path):
    """The key follows the file, and it uses forward slashes on every system."""
    key = embed.clip_key(tmp_path / "call.wav")
    assert key.endswith("call.wav")
    assert "\\" not in key


class CaptureEncoder:
    layers = 2

    def encode_many(self, windows, sr):
        self.windows = np.asarray(windows).copy()
        return np.zeros((len(windows), encoder.EMBED_DIM), dtype=np.float32)


def test_dataset_embed_pads_short_acted_clips_at_the_end(monkeypatch):
    signal = np.arange(2 * audio.SAMPLE_RATE, dtype=np.float32)
    monkeypatch.setattr(audio, "telephony_signal", lambda path: signal)
    capture = CaptureEncoder()

    got = embed.embed_dataset_clip("short.wav", encoder=capture)

    assert capture.windows.shape == (1, audio.WINDOW_SAMPLES)
    assert np.array_equal(capture.windows[0, : signal.size], signal)
    assert np.count_nonzero(capture.windows[0, signal.size :]) == 0
    assert got.pipeline == embed.EMBEDDING_PIPELINE
    assert got.encoder_layers == 2


def test_dataset_embed_center_crops_long_acted_clips(monkeypatch):
    signal = np.arange(5 * audio.SAMPLE_RATE, dtype=np.float32)
    monkeypatch.setattr(audio, "telephony_signal", lambda path: signal)
    capture = CaptureEncoder()

    embed.embed_dataset_clip("acted.wav", encoder=capture)

    start = (signal.size - audio.WINDOW_SAMPLES) // 2
    assert capture.windows.shape == (1, audio.WINDOW_SAMPLES)
    assert np.array_equal(capture.windows[0], signal[start : start + audio.WINDOW_SAMPLES])


def test_dataset_embed_uses_sliding_windows_for_long_recordings(monkeypatch):
    signal = np.arange(6 * audio.SAMPLE_RATE, dtype=np.float32)
    monkeypatch.setattr(audio, "telephony_signal", lambda path: signal)
    capture = CaptureEncoder()

    embed.embed_dataset_clip("roleplay.wav", encoder=capture)

    assert capture.windows.shape == (3, audio.WINDOW_SAMPLES)
    assert np.array_equal(capture.windows[0], signal[: audio.WINDOW_SAMPLES])
    assert np.array_equal(capture.windows[1], signal[audio.HOP_SAMPLES : audio.HOP_SAMPLES + audio.WINDOW_SAMPLES])
    assert np.array_equal(capture.windows[2], signal[2 * audio.HOP_SAMPLES : 2 * audio.HOP_SAMPLES + audio.WINDOW_SAMPLES])


# --- the dataset run over a whole frozen split ----------------------------


class FakeEncoder:
    """Gives fixed unit vectors, so the batch test needs no model weights."""

    layers = 6

    def __init__(self):
        self.clips = 0

    def encode_many(self, windows, sr=audio.SAMPLE_RATE):
        self.clips += 1
        rows = np.asarray(windows, dtype=np.float32)
        value = np.float32(1.0 / np.sqrt(encoder.EMBED_DIM))
        return np.full((rows.shape[0], encoder.EMBED_DIM), value, dtype=np.float32)


@pytest.fixture()
def folder():
    """A temp folder inside the repo, so a clip key stays relative."""
    base = Path(tempfile.mkdtemp(prefix="_a6_test_", dir=encoder.ROOT / "data"))
    try:
        yield base
    finally:
        shutil.rmtree(base, ignore_errors=True)


def write_clip(path, seconds=2.0, seed=0):
    rng = np.random.default_rng(seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, rng.normal(0.0, 0.1, int(seconds * audio.SAMPLE_RATE)), audio.SAMPLE_RATE)


def write_split(path, names):
    lines = ["file_name,speaker_id,pile,language,script_id"]
    lines += [f"{name},actor_01,train,en,02" for name in names]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_the_run_embeds_every_clip_of_a_split(folder):
    raw = folder / "raw"
    write_clip(raw / "03-01-05-01-02-01-03.wav", seed=1)
    write_clip(raw / "03-01-05-01-02-01-04.wav", seed=2)
    split = folder / "train.csv"
    write_split(split, ["03-01-05-01-02-01-03.wav", "03-01-05-01-02-01-04.wav"])

    report = embed.run_split(
        split, out_dir=folder / "emb", raw_dir=raw,
        manifest_path=folder / "no-manifest.csv", encoder=FakeEncoder(),
    )

    assert report.done == 2 and report.skipped == []
    written = sorted((folder / "emb").glob("*.npz"))
    assert len(written) == 2
    one = embed.load(written[0])
    assert one.encoder_layers == 6
    assert one.pipeline == embed.EMBEDDING_PIPELINE
    assert len(one) == 1  # a 2 s clip becomes one padded window


def test_the_run_names_a_clip_with_no_audio(folder):
    raw = folder / "raw"
    write_clip(raw / "here.wav")
    split = folder / "train.csv"
    write_split(split, ["here.wav", "gone.wav"])

    report = embed.run_split(
        split, out_dir=folder / "emb", raw_dir=raw,
        manifest_path=folder / "no-manifest.csv", encoder=FakeEncoder(),
    )

    assert report.done == 1
    assert report.skipped == [("gone.wav", "no audio file")]


def test_the_run_goes_on_after_a_bad_audio_file(folder):
    raw = folder / "raw"
    write_clip(raw / "good.wav", seed=3)
    (raw / "bad.wav").write_text("not a wav file", encoding="utf-8")
    split = folder / "train.csv"
    write_split(split, ["bad.wav", "good.wav"])

    report = embed.run_split(
        split, out_dir=folder / "emb", raw_dir=raw,
        manifest_path=folder / "no-manifest.csv", encoder=FakeEncoder(),
    )

    assert report.saved == ["good.wav"]
    assert [name for name, _ in report.skipped] == ["bad.wav"]
    assert report.skipped[0][1] != "no audio file"
    assert len(list((folder / "emb").glob("*.npz"))) == 1


def test_the_run_stops_at_the_trial_limit(folder):
    raw = folder / "raw"
    names = [f"clip_{i}.wav" for i in range(3)]
    for i, name in enumerate(names):
        write_clip(raw / name, seed=10 + i)
    split = folder / "train.csv"
    write_split(split, names)

    report = embed.run_split(
        split, out_dir=folder / "emb", raw_dir=raw,
        manifest_path=folder / "no-manifest.csv", encoder=FakeEncoder(), limit=2,
    )

    assert report.saved == names[:2]
    assert len(list((folder / "emb").glob("*.npz"))) == 2


def test_every_shipped_train_clip_name_has_a_path():
    names = [name for _, name in embed.split_clips(encoder.ROOT / "data" / "splits" / "train.csv")]
    assert embed.locate_clips(names) != {}
    where = embed.locate_clips(names)
    assert len(where) == len(set(names)) == 4240
    assert all(path.name.casefold() in where for path in where.values())


def test_a_clip_outside_the_repo_gets_a_file_name_without_a_colon():
    emb = embed.Embedding(path="C:/tmp/x.wav", vectors=np.zeros((0, encoder.EMBED_DIM), np.float32))
    name = embed.file_for(emb).name
    assert ":" not in name and name.endswith(".npz")
