"""Tests for groutx.embed (work unit A6, the one-clip part).

The dataset run waits for C2. This file proves the shape of the unit: one
clip in, one vector per window out, every vector with a key that holds the
clip path and the window number, and a file that reads back the same numbers.
"""

import numpy as np
import pytest
import soundfile as sf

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
