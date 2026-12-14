from __future__ import annotations

from dataclasses import dataclass

from casmi.candidate_features import (
    build_candidate_features,
)


@dataclass
class FullCandidate:

    mass_error_ppm: float = 1.5
    mass_score: float = 0.95

    cosine_score: float = 0.88
    spectral_entropy: float = 0.76

    support_count: int = 4
    support_ratio: float = 0.80

    query_spectra: int = 5
    initial_rank: int = 3


@dataclass
class EmptyCandidate:
    pass


def test_build_candidate_features_returns_dict() -> None:

    candidate = FullCandidate()

    result = build_candidate_features(
        candidate
    )

    assert isinstance(
        result,
        dict,
    )


def test_build_candidate_features_contains_all_fields() -> None:

    candidate = FullCandidate()

    result = build_candidate_features(
        candidate
    )

    expected_keys = {

        "mass_error_ppm",

        "mass_score",

        "cosine_score",

        "spectral_entropy",

        "support_count",

        "support_ratio",

        "query_spectra",

        "candidate_rank",
    }

    assert set(result.keys()) == expected_keys


def test_build_candidate_features_reads_values() -> None:

    candidate = FullCandidate()

    result = build_candidate_features(
        candidate
    )

    assert result["mass_error_ppm"] == 1.5

    assert result["mass_score"] == 0.95

    assert result["cosine_score"] == 0.88

    assert result["spectral_entropy"] == 0.76

    assert result["support_count"] == 4.0

    assert result["support_ratio"] == 0.80

    assert result["query_spectra"] == 5.0

    assert result["candidate_rank"] == 3.0


def test_build_candidate_features_missing_attributes() -> None:

    candidate = EmptyCandidate()

    result = build_candidate_features(
        candidate
    )

    assert result == {
        "mass_error_ppm": 0.0,
        "mass_score": 0.0,
        "cosine_score": 0.0,
        "spectral_entropy": 0.0,
        "support_count": 0.0,
        "support_ratio": 0.0,
        "query_spectra": 0.0,
        "candidate_rank": 0.0,
    }


def test_build_candidate_features_converts_numeric_types() -> None:

    class Candidate:

        mass_error_ppm = "12.5"

        mass_score = "0.8"

        cosine_score = "0.7"

        spectral_entropy = "0.6"

        support_count = "5"

        support_ratio = "0.4"

        query_spectra = "3"

        initial_rank = "2"

    result = build_candidate_features(
        Candidate()
    )

    assert result["mass_error_ppm"] == 12.5

    assert result["mass_score"] == 0.8

    assert result["cosine_score"] == 0.7

    assert result["spectral_entropy"] == 0.6

    assert result["support_count"] == 5.0

    assert result["support_ratio"] == 0.4

    assert result["query_spectra"] == 3.0

    assert result["candidate_rank"] == 2.0


def test_build_candidate_features_invalid_values_become_zero() -> None:

    class Candidate:

        mass_error_ppm = object()

        mass_score = object()

        cosine_score = object()

        spectral_entropy = object()

        support_count = object()

        support_ratio = object()

        query_spectra = object()

        initial_rank = object()

    result = build_candidate_features(
        Candidate()
    )

    assert result == {
        "mass_error_ppm": 0.0,
        "mass_score": 0.0,
        "cosine_score": 0.0,
        "spectral_entropy": 0.0,
        "support_count": 0.0,
        "support_ratio": 0.0,
        "query_spectra": 0.0,
        "candidate_rank": 0.0,
    }