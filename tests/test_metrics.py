import pytest

from casmi.metrics import (
    reciprocal_rank_at_k,
    mrr_at_k,
    recall_at_k,
)


# ============================================================
# Reciprocal Rank
# ============================================================

def test_reciprocal_rank_first_position():
    assert reciprocal_rank_at_k(["A", "B", "C"], "A", 25) == 1.0


def test_reciprocal_rank_second_position():
    assert reciprocal_rank_at_k(["A", "B", "C"], "B", 25) == 0.5


def test_reciprocal_rank_third_position():
    assert reciprocal_rank_at_k(["A", "B", "C"], "C", 25) == pytest.approx(1 / 3)


def test_reciprocal_rank_candidate_not_found():
    assert reciprocal_rank_at_k(["A", "B", "C"], "Z", 25) == 0.0


def test_reciprocal_rank_respects_k():
    assert reciprocal_rank_at_k(["A", "B", "C"], "C", 2) == 0.0


def test_reciprocal_rank_candidate_outside_k():
    assert reciprocal_rank_at_k(["A", "B", "C"], "C", 3) == pytest.approx(1 / 3)


def test_reciprocal_rank_empty_predictions():
    assert reciprocal_rank_at_k([], "A", 25) == 0.0


# ============================================================
# Mean Reciprocal Rank (MRR@K)
# ============================================================

def test_mrr():
    predictions = {
        "m1": ["A", "B"],
        "m2": ["Z"],
    }

    truth = {
        "m1": "B",
        "m2": "Z",
    }

    assert mrr_at_k(predictions, truth, 25) == pytest.approx(0.75)


def test_mrr_all_correct_candidates_first():
    predictions = {
        "m1": ["A", "B"],
        "m2": ["Z", "X"],
    }

    truth = {
        "m1": "A",
        "m2": "Z",
    }

    assert mrr_at_k(predictions, truth, 25) == 1.0


def test_mrr_no_correct_candidates():
    predictions = {
        "m1": ["A", "B"],
        "m2": ["X", "Y"],
    }

    truth = {
        "m1": "Z",
        "m2": "W",
    }

    assert mrr_at_k(predictions, truth, 25) == 0.0


def test_mrr_missing_predictions():
    predictions = {
        "m1": ["A", "B"],
    }

    truth = {
        "m1": "B",
        "m2": "Z",
    }

    assert mrr_at_k(predictions, truth, 25) == pytest.approx(0.25)


def test_mrr_respects_k():
    predictions = {
        "m1": ["A", "B", "C"],
    }

    truth = {
        "m1": "C",
    }

    assert mrr_at_k(predictions, truth, 2) == 0.0
    assert mrr_at_k(predictions, truth, 3) == pytest.approx(1 / 3)


# ============================================================
# Recall@K
# ============================================================

def test_recall_at_k():
    predictions = {
        "m1": ["A", "B"],
        "m2": ["Z"],
        "m3": ["X", "Y"],
    }

    truth = {
        "m1": "B",
        "m2": "Z",
        "m3": "W",
    }

    assert recall_at_k(predictions, truth, 25) == pytest.approx(2 / 3)


def test_recall_at_k_all_candidates_recovered():
    predictions = {
        "m1": ["A", "B"],
        "m2": ["Z", "X"],
    }

    truth = {
        "m1": "A",
        "m2": "Z",
    }

    assert recall_at_k(predictions, truth, 25) == 1.0


def test_recall_at_k_no_candidates_recovered():
    predictions = {
        "m1": ["A", "B"],
        "m2": ["X", "Y"],
    }

    truth = {
        "m1": "Z",
        "m2": "W",
    }

    assert recall_at_k(predictions, truth, 25) == 0.0


def test_recall_at_k_respects_k():
    predictions = {
        "m1": ["A", "B", "C"],
    }

    truth = {
        "m1": "C",
    }

    assert recall_at_k(predictions, truth, 2) == 0.0
    assert recall_at_k(predictions, truth, 3) == 1.0


def test_recall_at_k_missing_predictions():
    predictions = {
        "m1": ["A", "B"],
    }

    truth = {
        "m1": "B",
        "m2": "Z",
    }

    assert recall_at_k(predictions, truth, 25) == 0.5
