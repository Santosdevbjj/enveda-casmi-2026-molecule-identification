from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from casmi.ranker import (
    CandidateRanker,
    rrf_score_from_rank,
)


def make_training_data() -> tuple[np.ndarray, np.ndarray]:
    X = np.array(
        [
            [0.0, 0.1],
            [0.1, 0.2],
            [0.2, 0.3],
            [0.8, 0.9],
            [0.9, 1.0],
            [1.0, 1.1],
        ],
        dtype=np.float32,
    )
    y = np.array([0, 0, 0, 1, 1, 1], dtype=np.int32)
    return X, y


def test_ranker_creation() -> None:
    ranker = CandidateRanker()
    assert ranker.model is not None


def test_ranker_fit() -> None:
    X, y = make_training_data()
    ranker = CandidateRanker()
    ranker.fit(X, y)
    assert hasattr(ranker.model, "classes_")


def test_ranker_predict_shape() -> None:
    X, y = make_training_data()
    ranker = CandidateRanker()
    ranker.fit(X, y)
    predictions = ranker.predict(X)
    assert predictions.shape == (len(X),)


def test_ranker_predict_range() -> None:
    X, y = make_training_data()
    ranker = CandidateRanker()
    ranker.fit(X, y)
    predictions = ranker.predict(X)
    assert np.all(predictions >= 0.0)
    assert np.all(predictions <= 1.0)


def test_predict_on_unfitted_model_returns_zeros() -> None:
    ranker = CandidateRanker()
    X_test = np.array([[0.2, 0.4], [0.7, 0.9]], dtype=np.float64)
    preds = ranker.predict(X_test)
    assert preds.shape == (2,)
    np.testing.assert_allclose(preds, np.zeros(2, dtype=np.float64))


def test_ranker_save_model(tmp_path: Path) -> None:
    X, y = make_training_data()
    ranker = CandidateRanker(rrf_weight=0.6, ml_weight=0.4)
    ranker.fit(X, y)
    output_file = tmp_path / "model.joblib"
    ranker.save(output_file)
    assert output_file.exists()


def test_ranker_load_model(tmp_path: Path) -> None:
    X, y = make_training_data()
    trained_ranker = CandidateRanker(rrf_weight=0.7, ml_weight=0.3, rrf_offset=5.0)
    trained_ranker.fit(X, y)
    model_path = tmp_path / "model.joblib"
    trained_ranker.save(model_path)

    loaded_ranker = CandidateRanker()
    loaded_ranker.load(model_path)

    assert loaded_ranker.rrf_weight == pytest.approx(0.7)
    assert loaded_ranker.ml_weight == pytest.approx(0.3)
    assert loaded_ranker.rrf_offset == pytest.approx(5.0)

    original_predictions = trained_ranker.predict(X)
    loaded_predictions = loaded_ranker.predict(X)
    np.testing.assert_allclose(
        original_predictions,
        loaded_predictions,
        rtol=1e-10,
        atol=1e-10,
    )


def test_from_file(tmp_path: Path) -> None:
    X, y = make_training_data()
    trained_ranker = CandidateRanker(rrf_weight=0.2, ml_weight=0.8)
    trained_ranker.fit(X, y)
    model_path = tmp_path / "ranker_from_file.joblib"
    trained_ranker.save(model_path)

    restored = CandidateRanker.from_file(model_path)
    assert restored.ml_weight == pytest.approx(0.8)
    np.testing.assert_allclose(restored.predict(X), trained_ranker.predict(X))


def test_ranker_predictions_are_deterministic() -> None:
    X, y = make_training_data()
    ranker = CandidateRanker()
    ranker.fit(X, y)
    first = ranker.predict(X)
    second = ranker.predict(X)
    np.testing.assert_allclose(first, second)


def test_rrf_score_positive() -> None:
    assert rrf_score_from_rank(1.0, offset=3.0) == pytest.approx(0.25)
    assert rrf_score_from_rank(1.0, offset=3.0) > rrf_score_from_rank(2.0, offset=3.0)
    assert rrf_score_from_rank(2.0, offset=3.0) > rrf_score_from_rank(5.0, offset=3.0)


def test_rrf_score_invalid_values() -> None:
    assert rrf_score_from_rank(0.0) == 0.0
    assert rrf_score_from_rank(-2.0) == 0.0
    assert rrf_score_from_rank(float("nan")) == 0.0
    assert rrf_score_from_rank(float("inf")) == 0.0
    assert rrf_score_from_rank(True) == 0.0  # type: ignore[arg-type]


def test_compute_rrf_scores() -> None:
    ranker = CandidateRanker(rrf_offset=3.0)
    candidates = [
        {"inchikey14": "MOL1", "candidate_rank": 1, "source_ranks": {"lib": 1, "mass": 2}},
        {"inchikey14": "MOL2", "candidate_rank": 4, "source_ranks": {"lib": 10}},
    ]
    scores = ranker.compute_rrf_scores(candidates)
    assert scores.shape == (2,)
    assert scores[0] > scores[1]


def test_rerank_returns_same_count_and_preserves_retrieval_score() -> None:
    ranker = CandidateRanker()
    candidates = [
        {"inchikey14": "AAA", "score": 0.92, "neural_score": 0.40},
        {"inchikey14": "BBB", "score": 0.55, "neural_score": 0.85},
        {"inchikey14": "CCC", "score": 0.30, "neural_score": 0.20},
    ]
    ranked = ranker.rerank_candidates(candidates, use_rrf=False, use_rank1_gate=False)
    assert len(ranked) == 3
    assert ranked[0]["inchikey14"] == "BBB"
    assert ranked[0]["retrieval_score"] == pytest.approx(0.55)
    assert ranked[1]["retrieval_score"] == pytest.approx(0.92)


def test_rerank_deduplicates_candidates() -> None:
    ranker = CandidateRanker()
    candidates = [
        {"inchikey14": "AAA", "score": 1.0},
        {"inchikey14": "AAA", "score": 0.9},
        {"inchikey14": "BBB", "score": 0.8},
    ]
    ranked = ranker.rerank_candidates(candidates, use_rrf=False, use_rank1_gate=False)
    keys = [c["inchikey14"] for c in ranked]
    assert keys.count("AAA") == 1
    assert len(ranked) == 2


def test_candidate_rank_is_reassigned() -> None:
    ranker = CandidateRanker()
    candidates = [
        {"inchikey14": "A", "score": 0.2, "neural_score": 0.1},
        {"inchikey14": "B", "score": 0.9, "neural_score": 0.95},
    ]
    ranked = ranker.rerank_candidates(candidates, use_rrf=False, use_rank1_gate=False)
    assert [c["candidate_rank"] for c in ranked] == [1.0, 2.0]


def test_rank1_gate_preserves_strong_leader() -> None:
    ranker = CandidateRanker(top_protection_min_score=0.80)
    candidates = [
        {"inchikey14": "STRONG_LEADER", "score": 0.95, "neural_score": 0.65},
        {"inchikey14": "WEAK_CHALLENGER", "score": 0.40, "neural_score": 0.72},
    ]
    ranked = ranker.rerank_candidates(candidates, use_rrf=True, use_rank1_gate=True)
    assert ranked[0]["inchikey14"] == "STRONG_LEADER"