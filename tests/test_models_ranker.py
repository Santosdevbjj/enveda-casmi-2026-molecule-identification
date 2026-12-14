from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.exceptions import NotFittedError

from casmi.models.ranker import CandidateRanker


def make_training_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "f1": [0.0, 0.1, 0.2, 0.8, 0.9, 1.0],
            "f2": [0.0, 0.1, 0.2, 0.8, 0.9, 1.0],
            "is_correct": [0, 0, 0, 1, 1, 1],
        }
    )


def test_create_ranker() -> None:
    ranker = CandidateRanker.create(["f1", "f2"])
    assert ranker.feature_names == ["f1", "f2"]
    assert ranker.model is not None
    assert not ranker.is_fitted()


def test_create_rejects_empty_or_duplicate_features() -> None:
    with pytest.raises(ValueError):
        CandidateRanker.create([])
    with pytest.raises(ValueError):
        CandidateRanker.create(["f1", "f1"])


def test_matrix_returns_numpy_array() -> None:
    ranker = CandidateRanker.create(["f1", "f2"])
    frame = make_training_frame()
    matrix = ranker._matrix(frame)
    assert isinstance(matrix, np.ndarray)
    assert matrix.shape == (6, 2)
    assert matrix.dtype == np.float32


def test_matrix_empty_dataframe_raises() -> None:
    ranker = CandidateRanker.create(["f1", "f2"])
    with pytest.raises(ValueError):
        ranker._matrix(pd.DataFrame(columns=["f1", "f2"]))


def test_matrix_missing_feature() -> None:
    ranker = CandidateRanker.create(["f1", "missing_feature"])
    frame = make_training_frame()
    with pytest.raises(ValueError):
        ranker._matrix(frame)


def test_matrix_replaces_nan_and_inf() -> None:
    ranker = CandidateRanker.create(["f1", "f2"])
    frame = pd.DataFrame(
        {
            "f1": [np.nan, np.inf, -np.inf],
            "f2": [1.0, 2.0, 3.0],
        }
    )
    matrix = ranker._matrix(frame)
    assert np.isfinite(matrix).all()
    assert matrix[0, 0] == 0.0
    assert matrix[1, 0] == 0.0
    assert matrix[2, 0] == 0.0


def test_fit_success() -> None:
    ranker = CandidateRanker.create(["f1", "f2"])
    frame = make_training_frame()
    fitted = ranker.fit(frame)
    assert fitted is ranker
    assert ranker.is_fitted()
    assert hasattr(ranker.model, "classes_")


def test_fit_missing_target_column() -> None:
    ranker = CandidateRanker.create(["f1", "f2"])
    frame = make_training_frame().drop(columns=["is_correct"])
    with pytest.raises(ValueError):
        ranker.fit(frame)


def test_fit_requires_two_classes() -> None:
    ranker = CandidateRanker.create(["f1", "f2"])
    frame = pd.DataFrame(
        {
            "f1": [1, 2, 3],
            "f2": [4, 5, 6],
            "is_correct": [1, 1, 1],
        }
    )
    with pytest.raises(ValueError):
        ranker.fit(frame)


def test_fit_rejects_invalid_target_values() -> None:
    ranker = CandidateRanker.create(["f1", "f2"])
    frame = pd.DataFrame(
        {
            "f1": [0.1, 0.5, 0.9],
            "f2": [0.2, 0.6, 0.8],
            "is_correct": [0, 2, 1],
        }
    )
    with pytest.raises(ValueError):
        ranker.fit(frame)


def test_predict_scores_before_fit_raises() -> None:
    ranker = CandidateRanker.create(["f1", "f2"])
    frame = make_training_frame()
    with pytest.raises(NotFittedError):
        ranker.predict_scores(frame)


def test_predict_scores_returns_probabilities() -> None:
    ranker = CandidateRanker.create(["f1", "f2"])
    frame = make_training_frame()
    ranker.fit(frame)
    scores = ranker.predict_scores(frame)
    assert isinstance(scores, np.ndarray)
    assert len(scores) == len(frame)
    assert np.all(scores >= 0.0)
    assert np.all(scores <= 1.0)


def test_feature_importances_before_fit_raises() -> None:
    ranker = CandidateRanker.create(["f1", "f2"])
    with pytest.raises(NotFittedError):
        ranker.feature_importances()


def test_feature_importances_after_fit() -> None:
    ranker = CandidateRanker.create(["f1", "f2"])
    frame = make_training_frame()
    ranker.fit(frame)
    imp = ranker.feature_importances()
    assert list(imp.columns) == ["feature", "importance"]
    assert set(imp["feature"]) == {"f1", "f2"}
    assert len(imp) == 2


def test_save_and_load(tmp_path: Path) -> None:
    ranker = CandidateRanker.create(["f1", "f2"])
    frame = make_training_frame()
    ranker.fit(frame)

    model_path = tmp_path / "ranker.joblib"
    ranker.save(model_path)

    loaded = CandidateRanker.load(model_path)
    assert loaded.feature_names == ["f1", "f2"]
    assert loaded.is_fitted()

    original_scores = ranker.predict_scores(frame)
    loaded_scores = loaded.predict_scores(frame)
    np.testing.assert_allclose(original_scores, loaded_scores)


def test_save_creates_directory(tmp_path: Path) -> None:
    ranker = CandidateRanker.create(["f1", "f2"])
    frame = make_training_frame()
    ranker.fit(frame)

    model_path = tmp_path / "nested" / "deeper" / "ranker.joblib"
    ranker.save(model_path)
    assert model_path.exists()


def test_load_invalid_payload_raises(tmp_path: Path) -> None:
    bad_path = tmp_path / "bad.joblib"
    joblib.dump({"unexpected": 123}, bad_path)
    with pytest.raises(ValueError):
        CandidateRanker.load(bad_path)