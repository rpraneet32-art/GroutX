"""Focused checks for A8's label alignment and head provenance."""

from types import SimpleNamespace

import numpy as np
import pytest

from eval import dev_run
from groutx import embed
from groutx.embed import EMBEDDING_PIPELINE, Embedding


class FakeHeads:
    n_train = 20
    encoder_layers = 2
    embedding_pipeline = EMBEDDING_PIPELINE
    state = SimpleNamespace(classes_=np.arange(5))

    def __init__(self, split_hash):
        self.train_split_sha256 = split_hash

    def predict(self, vectors):
        n = len(vectors)
        return SimpleNamespace(
            arousal=np.linspace(-0.5, 0.5, n),
            valence=np.linspace(0.5, -0.5, n),
            state=np.arange(n) % 5,
        )


def setup_eval(monkeypatch, tmp_path, labels=None, heads_changes=None):
    split = tmp_path / "train.csv"
    split.write_text("dataset,speaker\nD,TRAIN_1\n", encoding="utf-8")
    split_hash = dev_run.sha256_file(split)
    heads = FakeHeads(split_hash)
    for name, value in (heads_changes or {}).items():
        setattr(heads, name, value)
    items = labels or [
        {"t": float(i), "arousal": -0.5 + 0.25 * i,
         "valence": 0.5 - 0.25 * i, "state": i}
        for i in range(5)
    ]
    embedded = Embedding(
        path="clip.wav",
        vectors=np.zeros((5, 1024), dtype=np.float32),
        hop_s=1.0,
        pipeline=EMBEDDING_PIPELINE,
        encoder_layers=2,
    )
    monkeypatch.setattr(dev_run, "check_labels", lambda *args: [])
    monkeypatch.setattr(dev_run, "read_labels", lambda path: {"clip.wav": items})
    monkeypatch.setattr(dev_run, "embed_dataset_clip", lambda *args, **kwargs: embedded)
    monkeypatch.setattr(dev_run.Heads, "load", lambda path: heads)
    return split, heads


def evaluate(split, tmp_path, cache_path=None):
    return dev_run.evaluate(
        "labels.csv", "calibration.csv", tmp_path, "heads.joblib", split,
        embedding_cache_path=cache_path,
    )


def test_a8_scores_all_labels_on_matching_windows(monkeypatch, tmp_path):
    split, _ = setup_eval(monkeypatch, tmp_path)

    count, ccc_a, ccc_v, uar = evaluate(split, tmp_path)

    assert count == 5
    assert ccc_a == pytest.approx(1.0)
    assert ccc_v == pytest.approx(1.0)
    assert uar == pytest.approx(1.0)


def test_a8_uses_the_layer_count_recorded_in_the_heads(monkeypatch, tmp_path):
    split, heads = setup_eval(monkeypatch, tmp_path, heads_changes={"encoder_layers": 4})
    seen = {}
    embedded = Embedding(
        path="clip.wav",
        vectors=np.zeros((5, 1024), dtype=np.float32),
        hop_s=1.0,
        pipeline=EMBEDDING_PIPELINE,
        encoder_layers=4,
    )

    def capture(path, layers=None):
        seen["layers"] = layers
        return embedded

    monkeypatch.setattr(dev_run, "embed_dataset_clip", capture)

    evaluate(split, tmp_path)

    assert seen["layers"] == 4


def test_a8_rejects_off_grid_label_times(monkeypatch, tmp_path):
    split, _ = setup_eval(monkeypatch, tmp_path)
    labels = [{"t": 0.25, "arousal": 0.0, "valence": 0.0, "state": 0}]
    monkeypatch.setattr(dev_run, "read_labels", lambda path: {"clip.wav": labels})

    with pytest.raises(ValueError, match="not on the 1-second embedding grid"):
        evaluate(split, tmp_path)


def test_a8_rejects_label_without_a_window(monkeypatch, tmp_path):
    split, _ = setup_eval(monkeypatch, tmp_path)
    labels = [{"t": 5.0, "arousal": 0.0, "valence": 0.0, "state": 0}]
    monkeypatch.setattr(dev_run, "read_labels", lambda path: {"clip.wav": labels})

    with pytest.raises(ValueError, match="no matching embedding window"):
        evaluate(split, tmp_path)


def test_a8_rejects_duplicate_label_times(monkeypatch, tmp_path):
    split, _ = setup_eval(monkeypatch, tmp_path)
    labels = [
        {"t": 0.0, "arousal": 0.0, "valence": 0.0, "state": 0},
        {"t": 0.0, "arousal": 0.0, "valence": 0.0, "state": 1},
    ]
    monkeypatch.setattr(dev_run, "read_labels", lambda path: {"clip.wav": labels})

    with pytest.raises(ValueError, match="duplicate label time"):
        evaluate(split, tmp_path)


@pytest.mark.parametrize(
    "change,message",
    [
        ({"train_split_sha256": "wrong"}, "current train split"),
        ({"train_split_sha256": None}, "do not record a train split"),
        ({"encoder_layers": None}, "do not record a positive encoder layer count"),
        ({"encoder_layers": 0}, "do not record a positive encoder layer count"),
        ({"embedding_pipeline": "old-pipeline"}, "different or unrecorded"),
        ({"embedding_pipeline": None}, "different or unrecorded"),
    ],
)
def test_a8_rejects_unverifiable_head_provenance(
    monkeypatch, tmp_path, change, message
):
    split, _ = setup_eval(monkeypatch, tmp_path, heads_changes=change)

    with pytest.raises(ValueError, match=message):
        evaluate(split, tmp_path)


def test_a8_requires_all_five_states_in_calibration(monkeypatch, tmp_path):
    labels = [
        {"t": float(i), "arousal": 0.0, "valence": 0.0, "state": i}
        for i in range(4)
    ]
    split, _ = setup_eval(monkeypatch, tmp_path, labels=labels)

    with pytest.raises(ValueError, match=r"five-state UAR.*missing states: \[4\]"):
        evaluate(split, tmp_path)


def test_a8_requires_all_five_states_in_trained_head(monkeypatch, tmp_path):
    split, _ = setup_eval(
        monkeypatch, tmp_path,
        heads_changes={"state": SimpleNamespace(classes_=np.arange(4))},
    )

    with pytest.raises(ValueError, match="trained state head must include all five"):
        evaluate(split, tmp_path)


def test_a8_reuses_embedding_cache_without_running_encoder(monkeypatch, tmp_path):
    split, _ = setup_eval(monkeypatch, tmp_path)
    audio = tmp_path / "clip.wav"
    audio.write_bytes(b"fake audio")
    vectors = np.zeros((5, 1024), dtype=np.float32)
    cache = tmp_path / "calibration_embeddings.joblib"
    embed.save_calibration_embeddings(
        {"clip.wav": embed.embedding_cache_entry(vectors, audio)}, 2, cache
    )

    def fail(*args, **kwargs):
        raise AssertionError("encoder fallback should not run")

    monkeypatch.setattr(dev_run, "embed_dataset_clip", fail)

    count, ccc_a, ccc_v, uar = evaluate(split, tmp_path, cache)

    assert count == 5
    assert ccc_a == pytest.approx(1.0)
    assert ccc_v == pytest.approx(1.0)
    assert uar == pytest.approx(1.0)


def test_a8_falls_back_when_embedding_cache_is_missing(monkeypatch, tmp_path):
    split, _ = setup_eval(monkeypatch, tmp_path)
    seen = {"calls": 0}
    fallback = dev_run.embed_dataset_clip

    def capture(*args, **kwargs):
        seen["calls"] += 1
        return fallback(*args, **kwargs)

    monkeypatch.setattr(dev_run, "embed_dataset_clip", capture)

    count, *_ = evaluate(split, tmp_path, tmp_path / "missing.joblib")

    assert count == 5
    assert seen["calls"] == 1


def test_a8_ignores_cache_when_audio_file_changed(monkeypatch, tmp_path):
    split, _ = setup_eval(monkeypatch, tmp_path)
    audio = tmp_path / "clip.wav"
    audio.write_bytes(b"old audio")
    vectors = np.zeros((5, 1024), dtype=np.float32)
    cache = tmp_path / "calibration_embeddings.joblib"
    embed.save_calibration_embeddings(
        {"clip.wav": embed.embedding_cache_entry(vectors, audio)}, 2, cache
    )
    audio.write_bytes(b"new audio with different bytes")
    seen = {"calls": 0}
    fallback = dev_run.embed_dataset_clip

    def capture(*args, **kwargs):
        seen["calls"] += 1
        return fallback(*args, **kwargs)

    monkeypatch.setattr(dev_run, "embed_dataset_clip", capture)

    evaluate(split, tmp_path, cache)

    assert seen["calls"] == 1
