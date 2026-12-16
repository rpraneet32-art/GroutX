"""Tests for groutx.isotonic (work unit A9). No model or audio needed."""

from __future__ import annotations

import joblib
import numpy as np
import pytest

from groutx import embed, isotonic


def test_fit_is_monotone_and_maps_to_probabilities():
    raw = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
    targets = [0, 0, 0, 0, 1, 1, 1, 1]

    cal = isotonic.fit(raw, targets)
    probs = cal.predict([0.05, 0.25, 0.55, 0.95])

    assert all(0.0 <= p <= 1.0 for p in probs)
    assert list(probs) == sorted(probs)
    assert probs[0] < probs[-1]
    assert cal.n_fit == 8


def test_fit_refuses_bad_inputs():
    with pytest.raises(ValueError, match="same length"):
        isotonic.fit([0.1, 0.2], [0, 1, 0])
    with pytest.raises(ValueError, match="at least 2"):
        isotonic.fit([0.5], [1])
    with pytest.raises(ValueError, match="0\\.\\.1"):
        isotonic.fit([0.1, 1.4], [0, 1])
    with pytest.raises(ValueError, match="0/1"):
        isotonic.fit([0.1, 0.9], [0, 2])
    with pytest.raises(ValueError, match="both classes"):
        isotonic.fit([0.1, 0.9], [1, 1])


def test_predict_rejects_out_of_range_and_empty():
    cal = isotonic.fit([0.1, 0.9], [0, 1])
    with pytest.raises(ValueError, match="0\\.\\.1"):
        cal.predict([1.2])
    assert cal.predict([]).size == 0


def test_save_and_load_give_same_predictions(tmp_path):
    cal = isotonic.fit([0.1, 0.4, 0.7, 0.9], [0, 0, 1, 1])
    path = cal.save(tmp_path / "d_calibrator.joblib")

    back = isotonic.DCalibrator.load(path)

    assert back.n_fit == cal.n_fit
    assert back.target == cal.target
    assert np.allclose(cal.predict([0.2, 0.5, 0.8]), back.predict([0.2, 0.5, 0.8]))


def test_reliability_counts_every_row_once():
    y = [0, 0, 1, 1]
    p = [0.05, 0.15, 0.85, 0.95]

    rows = isotonic.reliability(y, p, bins=2)

    assert sum(row["count"] for row in rows) == 4
    assert rows[0]["observed"] == 0.0
    assert rows[1]["observed"] == 1.0
    empty = isotonic.reliability([], [], bins=2)
    assert all(row["count"] == 0 and row["mean_pred"] is None for row in empty)


def test_cli_stops_when_calibration_labels_absent(tmp_path):
    code = isotonic.main(["--labels", str(tmp_path / "missing.csv")])
    assert code == 2


def test_raw_scores_use_cache_when_present(tmp_path):
    labels = tmp_path / "calibration.csv"
    labels.write_text(
        "path,t,arousal,valence,state,speaker\n"
        "roleplay/x.wav,3,0.1,0.2,0,s01\n"
        "roleplay/x.wav,5,0.1,0.2,3,s01\n",
        encoding="utf-8",
    )
    from groutx.heads import SCORE_SOURCE_HEADS

    cache = tmp_path / "raw.joblib"
    joblib.dump(
        {"layers": 24, "seed": 22, "source": SCORE_SOURCE_HEADS,
         "scores": {("roleplay/x.wav", 3): 0.42, ("roleplay/x.wav", 5): 0.17}},
        cache,
    )

    raw, targets = isotonic.raw_scores_for_labels(
        labels, tmp_path / "raw", layers=24, seed=22, cache_path=cache
    )

    assert list(raw) == pytest.approx([0.42, 0.17])
    assert list(targets) == [1.0, 0.0]


class _FixedHeads:
    """A stand-in trained heads file: every window says p(state 0) = 0.2."""

    encoder_layers = 2

    class state:
        classes_ = np.array([0, 1, 2, 3, 4])

        @staticmethod
        def predict_proba(X):
            return np.tile(np.array([0.2, 0.2, 0.2, 0.2, 0.2]), (len(X), 1))

    @classmethod
    def load(cls, path=None):
        return cls()


def test_precompute_writes_raw_and_embedding_caches(tmp_path, monkeypatch):
    from groutx.train import Heads

    monkeypatch.setattr(Heads, "load", classmethod(lambda cls, path=None: _FixedHeads()))

    template = tmp_path / "template.csv"
    template.write_text(
        "path,t,arousal,valence,state,speaker\n"
        "roleplay/x.wav,0,0.0,0.0,0,s01\n"
        "roleplay/x.wav,1,0.0,0.0,0,s01\n",
        encoding="utf-8",
    )
    audio_path = tmp_path / "raw" / "roleplay" / "x.wav"
    audio_path.parent.mkdir(parents=True)
    audio_path.write_bytes(b"audio")
    vectors = np.zeros((2, 1024), dtype=np.float32)
    vectors[0, 0] = 1.0
    vectors[1, 1] = 1.0
    monkeypatch.setattr(
        embed, "embed_dataset_clip",
        lambda path, layers=None: embed.Embedding(
            path=embed.clip_key(path),
            vectors=vectors,
            pipeline=embed.EMBEDDING_PIPELINE,
            encoder_layers=layers,
        ),
    )
    raw_cache = tmp_path / "raw.joblib"
    emb_cache = tmp_path / "emb.joblib"

    target = isotonic.precompute_raw_scores(
        tmp_path / "raw", layers=2, seed=22, out=raw_cache,
        template_path=template, progress=False, embedding_out=emb_cache,
    )

    from groutx.heads import SCORE_SOURCE_HEADS

    assert target == raw_cache
    scores = isotonic._load_raw_cache(raw_cache, 2, 22, SCORE_SOURCE_HEADS)
    assert scores is not None
    for index in range(len(vectors)):
        assert scores[("roleplay/x.wav", index)] == pytest.approx(0.2)
    clips = embed.load_calibration_embeddings(emb_cache, 2)
    got = embed.cached_embedding("roleplay/x.wav", audio_path, 2, clips)
    assert got is not None
    assert np.array_equal(got.vectors, vectors)


def test_cli_prints_reliability_on_fit(tmp_path, monkeypatch, capsys):
    cal = isotonic.fit([0.1, 0.9], [0, 1])
    monkeypatch.setattr(
        isotonic, "fit_with_scores",
        lambda *args, **kwargs: (cal, np.array([0.1, 0.9]), np.array([0.0, 1.0])),
    )

    code = isotonic.main(["--out", str(tmp_path / "d_calibrator.joblib")])

    assert code == 0
    out = capsys.readouterr().out
    assert "reliability on calibration" in out
    assert "pred" in out
    assert (tmp_path / "d_calibrator.joblib").is_file()
