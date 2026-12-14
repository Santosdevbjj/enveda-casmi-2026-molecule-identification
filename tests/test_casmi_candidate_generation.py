from __future__ import annotations

import pytest

from casmi.candidate_generation import (
    CandidateGenerator,
)


class DummyIndex:
    pass


def test_generator_stores_index() -> None:

    index = DummyIndex()

    generator = CandidateGenerator(
        index
    )

    assert generator.index is index


def test_generate_empty_hits() -> None:

    generator = CandidateGenerator(
        DummyIndex()
    )

    result = generator.generate(
        []
    )

    assert result == []


def test_generate_single_hit() -> None:

    generator = CandidateGenerator(
        DummyIndex()
    )

    hits = [
        {
            "inchikey14": "AAA",
            "score": 0.9,
        }
    ]

    result = generator.generate(
        hits
    )

    assert result == [
        (
            "AAA",
            0.9,
        )
    ]


def test_generate_keeps_best_score_per_key() -> None:

    generator = CandidateGenerator(
        DummyIndex()
    )

    hits = [
        {
            "inchikey14": "AAA",
            "score": 0.5,
        },
        {
            "inchikey14": "AAA",
            "score": 0.9,
        },
        {
            "inchikey14": "AAA",
            "score": 0.3,
        },
    ]

    result = generator.generate(
        hits
    )

    assert result == [
        (
            "AAA",
            0.9,
        )
    ]


def test_generate_deduplicates_candidates() -> None:

    generator = CandidateGenerator(
        DummyIndex()
    )

    hits = [
        {
            "inchikey14": "A",
            "score": 0.1,
        },
        {
            "inchikey14": "B",
            "score": 0.2,
        },
        {
            "inchikey14": "A",
            "score": 0.9,
        },
    ]

    result = generator.generate(
        hits
    )

    assert len(result) == 2


def test_generate_returns_sorted_descending() -> None:

    generator = CandidateGenerator(
        DummyIndex()
    )

    hits = [
        {
            "inchikey14": "A",
            "score": 0.2,
        },
        {
            "inchikey14": "B",
            "score": 0.9,
        },
        {
            "inchikey14": "C",
            "score": 0.5,
        },
    ]

    result = generator.generate(
        hits
    )

    assert result == [
        ("B", 0.9),
        ("C", 0.5),
        ("A", 0.2),
    ]


def test_generate_respects_top_n() -> None:

    generator = CandidateGenerator(
        DummyIndex()
    )

    hits = [
        {
            "inchikey14": f"K{i}",
            "score": float(i),
        }
        for i in range(10)
    ]

    result = generator.generate(
        hits,
        top_n=3,
    )

    assert len(result) == 3

    assert result[0][0] == "K9"


def test_generate_handles_equal_scores() -> None:

    generator = CandidateGenerator(
        DummyIndex()
    )

    hits = [
        {
            "inchikey14": "A",
            "score": 1.0,
        },
        {
            "inchikey14": "B",
            "score": 1.0,
        },
    ]

    result = generator.generate(
        hits
    )

    assert len(result) == 2


def test_generate_large_top_n() -> None:

    generator = CandidateGenerator(
        DummyIndex()
    )

    hits = [
        {
            "inchikey14": "A",
            "score": 0.9,
        }
    ]

    result = generator.generate(
        hits,
        top_n=500,
    )

    assert len(result) == 1


def test_generate_invalid_top_n() -> None:

    generator = CandidateGenerator(
        DummyIndex()
    )

    with pytest.raises(
        ValueError
    ):
        generator.generate(
            [],
            top_n=0,
        )