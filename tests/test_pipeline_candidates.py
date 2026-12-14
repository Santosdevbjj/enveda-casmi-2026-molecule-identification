from __future__ import annotations

import pytest

from casmi.pipeline.candidates import (
    Candidate,
    merge_candidates,
    reciprocal_rank_fusion,
)


def test_merge_candidates_empty_input() -> None:

    result = merge_candidates([])

    assert result == []


def test_merge_candidates_ignores_empty_inchikey() -> None:

    candidate = Candidate(
        smiles="CCO",
        inchikey14="",
        exact_mass=46.04,
    )

    result = merge_candidates(
        [[candidate]]
    )

    assert result == []


def test_merge_candidates_single_candidate() -> None:

    candidate = Candidate(
        smiles="CCO",
        inchikey14="ABC123",
        exact_mass=46.04,
    )

    result = merge_candidates(
        [[candidate]]
    )

    assert len(result) == 1

    assert result[0].inchikey14 == "ABC123"


def test_merge_candidates_deduplicates_by_key() -> None:

    first = Candidate(
        smiles="CCO",
        inchikey14="ABC123",
        exact_mass=46.04,
        source_scores={"library": 0.8},
    )

    second = Candidate(
        smiles="CCO",
        inchikey14="ABC123",
        exact_mass=46.04,
        source_scores={"fingerprint": 0.9},
    )

    result = merge_candidates(
        [
            [first],
            [second],
        ]
    )

    assert len(result) == 1

    merged = result[0]

    assert "library" in merged.source_scores

    assert "fingerprint" in merged.source_scores


def test_merge_candidates_merges_source_scores() -> None:

    first = Candidate(
        smiles="CCO",
        inchikey14="KEY001",
        exact_mass=46.04,
        source_scores={
            "library": 0.8,
        },
    )

    second = Candidate(
        smiles="CCO",
        inchikey14="KEY001",
        exact_mass=46.04,
        source_scores={
            "analog": 0.6,
        },
    )

    result = merge_candidates(
        [
            [first],
            [second],
        ]
    )

    candidate = result[0]

    assert candidate.source_scores == {
        "library": 0.8,
        "analog": 0.6,
    }


def test_merge_candidates_merges_source_ranks() -> None:

    first = Candidate(
        smiles="CCO",
        inchikey14="KEY001",
        exact_mass=46.04,
        source_ranks={
            "library": 1,
        },
    )

    second = Candidate(
        smiles="CCO",
        inchikey14="KEY001",
        exact_mass=46.04,
        source_ranks={
            "fingerprint": 5,
        },
    )

    result = merge_candidates(
        [
            [first],
            [second],
        ]
    )

    candidate = result[0]

    assert candidate.source_ranks == {
        "library": 1,
        "fingerprint": 5,
    }


def test_merge_candidates_merges_features() -> None:

    first = Candidate(
        smiles="CCO",
        inchikey14="KEY001",
        exact_mass=46.04,
        features={
            "mass_score": 0.9,
        },
    )

    second = Candidate(
        smiles="CCO",
        inchikey14="KEY001",
        exact_mass=46.04,
        features={
            "cosine_score": 0.8,
        },
    )

    result = merge_candidates(
        [
            [first],
            [second],
        ]
    )

    candidate = result[0]

    assert candidate.features == {
        "mass_score": 0.9,
        "cosine_score": 0.8,
    }


def test_rrf_requires_positive_constant() -> None:

    candidate = Candidate(
        smiles="CCO",
        inchikey14="KEY001",
        exact_mass=46.04,
    )

    with pytest.raises(ValueError):
        reciprocal_rank_fusion(
            [candidate],
            weights={},
            constant=0,
        )


def test_rrf_computes_score() -> None:

    candidate = Candidate(
        smiles="CCO",
        inchikey14="KEY001",
        exact_mass=46.04,
        source_ranks={
            "library": 1,
            "fingerprint": 5,
        },
    )

    result = reciprocal_rank_fusion(
        [candidate],
        weights={
            "library": 2.0,
            "fingerprint": 1.0,
        },
        constant=60,
    )

    expected = (
        2.0 / (60 + 1)
        +
        1.0 / (60 + 5)
    )

    assert result[0].final_score == pytest.approx(
        expected
    )


def test_rrf_ignores_invalid_ranks() -> None:

    candidate = Candidate(
        smiles="CCO",
        inchikey14="KEY001",
        exact_mass=46.04,
        source_ranks={
            "library": 0,
            "analog": -1,
        },
    )

    result = reciprocal_rank_fusion(
        [candidate],
        weights={},
    )

    assert result[0].final_score == 0.0


def test_rrf_sorts_by_score_descending() -> None:

    first = Candidate(
        smiles="CCO",
        inchikey14="A",
        exact_mass=46.04,
        source_ranks={
            "library": 1,
        },
    )

    second = Candidate(
        smiles="CCC",
        inchikey14="B",
        exact_mass=44.03,
        source_ranks={
            "library": 10,
        },
    )

    result = reciprocal_rank_fusion(
        [second, first],
        weights={},
    )

    assert result[0].inchikey14 == "A"

    assert result[1].inchikey14 == "B"


def test_rrf_uses_default_weight_when_missing() -> None:

    candidate = Candidate(
        smiles="CCO",
        inchikey14="KEY001",
        exact_mass=46.04,
        source_ranks={
            "unknown_source": 1,
        },
    )

    result = reciprocal_rank_fusion(
        [candidate],
        weights={},
    )

    expected = 1.0 / 61.0

    assert result[0].final_score == pytest.approx(
        expected
    )