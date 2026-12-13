"""Tests for groutx.train (work unit A7).

The real fit waits for C2 (audio) and C4 (labels), so every test here uses
made-up arrays: 1024-d vectors and the three targets. The point is the
contract, not accuracy on speech.
"""

import numpy as np
import pytest

from groutx.embed import EMBEDDING_PIPELINE
from groutx import train

DIM = 1024
N = 120


@pytest.fixture(scope="module")
def data():
    """Made-up rows, with a simple rule the heads can learn."""
    rng = np.random.default_rng(7)
    X = rng.normal(0.0, 0.3, (N, DIM)).astype(np.float32)
    w_a = rng.normal(0.0, 1.0, DIM)
    w_v = rng.normal(0.0, 1.0, DIM)
    arousal = np.clip(X @ w_a / 6.0, -1.0, 1.0)
    valence = np.clip(X @ w_v / 6.0, -1.0, 1.0)
    state = np.digitize(arousal, [-0.4, -0.1, 0.15, 0.45])  # 0 .. 4
    return X, arousal, valence, state


@pytest.fixture(scope="module")
def heads(data):
    X, a, v, s = data
    return train.fit(X, a, v, s)


def test_fit_keeps_the_rows_it_saw(heads):
    assert heads.n_train == N


def test_predictions_have_one_value_per_row_and_the_right_range(heads, data):
    X, _, _, _ = data
    got = heads.predict(X)
    assert len(got.arousal) == len(got.valence) == len(got.state) == N
    assert np.isfinite(got.arousal).all() and np.isfinite(got.valence).all()
    assert got.arousal.min() >= -1.0 and got.arousal.max() <= 1.0
    assert got.valence.min() >= -1.0 and got.valence.max() <= 1.0
    assert set(got.state.tolist()) <= set(train.STATES)
    assert got.state.dtype.kind in "iu"


def test_it_learns_the_rule_it_was_given(heads, data):
    """In-sample checks only: the real test is CCC on the calibration split."""
    X, a, v, s = data
    got = heads.predict(X)
    assert np.corrcoef(got.arousal, a)[0, 1] > 0.9
    assert np.corrcoef(got.valence, v)[0, 1] > 0.9
    assert (got.state == s).mean() > 0.9


def test_save_and_load_give_the_same_answers(heads, data, tmp_path):
    X, _, _, _ = data
    path = heads.save(tmp_path / "heads.joblib")
    assert path.is_file()

    back = train.Heads.load(path)
    assert back.n_train == heads.n_train
    first = heads.predict(X)
    again = back.predict(X)
    assert np.allclose(first.arousal, again.arousal)
    assert np.allclose(first.valence, again.valence)
    assert np.array_equal(first.state, again.state)


def artifact(path, pipeline=EMBEDDING_PIPELINE, layers=2):
    np.savez(path, pipeline=np.array(pipeline), encoder_layers=np.array(layers))
    return path


def test_fit_derives_provenance_from_split_and_artifacts(data, tmp_path):
    X, a, v, s = data
    split = tmp_path / "train.csv"
    split.write_text("dataset,speaker\nD,TRAIN_1\n", encoding="utf-8")
    artifacts = [
        artifact(tmp_path / "clip_a.npz"),
        artifact(tmp_path / "clip_b.npz"),
    ]

    fitted = train.fit(
        X, a, v, s,
        train_split_path=split,
        embedding_paths=artifacts,
    )
    saved = fitted.save(tmp_path / "heads.joblib")
    loaded = train.Heads.load(saved)

    assert loaded.train_split_sha256 == train.sha256_file(split)
    assert loaded.encoder_layers == 2
    assert loaded.embedding_pipeline == EMBEDDING_PIPELINE


def test_fit_refuses_artifacts_with_different_layers(data, tmp_path):
    X, a, v, s = data
    split = tmp_path / "train.csv"
    split.write_text("dataset,speaker\nD,TRAIN_1\n", encoding="utf-8")
    artifacts = [
        artifact(tmp_path / "clip_a.npz", layers=2),
        artifact(tmp_path / "clip_b.npz", layers=4),
    ]

    with pytest.raises(ValueError, match="different pipelines or layer counts"):
        train.fit(
            X, a, v, s,
            train_split_path=split,
            embedding_paths=artifacts,
        )


def test_fit_refuses_artifact_without_provenance(data, tmp_path):
    X, a, v, s = data
    split = tmp_path / "train.csv"
    split.write_text("dataset,speaker\nD,TRAIN_1\n", encoding="utf-8")
    bare = tmp_path / "bare.npz"
    np.savez(bare, vectors=np.zeros((1, DIM), dtype=np.float32))

    with pytest.raises(ValueError, match="does not record its embedding pipeline"):
        train.fit(
            X, a, v, s,
            train_split_path=split,
            embedding_paths=[bare],
        )


def test_fit_rejects_partial_head_provenance(data, tmp_path):
    X, a, v, s = data
    with pytest.raises(ValueError, match="must be provided together"):
        train.fit(X, a, v, s, embedding_paths=[artifact(tmp_path / "a.npz")])
    with pytest.raises(ValueError, match="must be provided together"):
        train.fit(X, a, v, s, train_split_path=tmp_path / "train.csv")


def test_a_missing_file_says_the_fit_waits_for_data(tmp_path):
    with pytest.raises(FileNotFoundError, match="C2 and C4"):
        train.Heads.load(tmp_path / "heads.joblib")


def test_empty_input_gives_empty_output(heads):
    got = heads.predict(np.zeros((0, DIM), dtype=np.float32))
    assert len(got.arousal) == len(got.valence) == len(got.state) == 0


def test_a_wrong_number_of_columns_is_refused(data):
    X, a, v, s = data
    with pytest.raises(ValueError, match="1024 columns"):
        train.fit(X[:, :100], a, v, s)


def test_a_nan_feature_is_refused(data):
    X, a, v, s = data
    bad = X.copy()
    bad[3, 5] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        train.fit(bad, a, v, s)


def test_a_missing_label_is_refused(data):
    X, a, v, s = data
    with pytest.raises(ValueError, match="one value per row"):
        train.fit(X, a[:-1], v, s)
    with pytest.raises(ValueError, match="one value per row"):
        train.fit(X, a, v, s[:-1])


def test_a_label_outside_its_range_is_refused(data):
    X, a, v, s = data
    bad = a.copy()
    bad[0] = 1.5
    with pytest.raises(ValueError, match="arousal must be in"):
        train.fit(X, bad, v, s)


def test_a_state_outside_the_five_is_refused(data):
    X, a, v, s = data
    bad = s.copy()
    bad[0] = 7
    with pytest.raises(ValueError, match="state must be in"):
        train.fit(X, a, v, bad)
    # 2.5 is inside 0 .. 4 but not a whole state.
    with pytest.raises(ValueError, match="whole number"):
        train.fit(X, a, v, np.full(N, 2.5))


def test_one_state_class_cannot_be_trained(data):
    X, a, v, _ = data
    with pytest.raises(ValueError, match="two classes"):
        train.fit(X, a, v, np.zeros(N, dtype=int))


def test_one_row_cannot_be_trained(data):
    X, a, v, s = data
    with pytest.raises(ValueError, match="at least 2 rows"):
        train.fit(X[:1], a[:1], v[:1], s[:1])
