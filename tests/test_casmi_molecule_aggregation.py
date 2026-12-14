from __future__ import annotations

import math
import pytest

from casmi.molecule_aggregation import _get_val, aggregate_molecule_candidates


def test_get_val_handles_valid_and_invalid_inputs() -> None:
    assert _get_val({"x": 10}, "x") == 10.0
    assert _get_val({"x": 0.75}, "x") == 0.75
    assert _get_val({"x": None}, "x", default=2.5) == 2.5
    assert _get_val({"x": True}, "x", default=1.0) == 1.0
    assert _get_val({"x": "nao_numerico"}, "x", default=-1.0) == -1.0
    assert _get_val({"x": float("nan")}, "x", default=0.0) == 0.0
    assert _get_val({"x": float("inf")}, "x", default=0.0) == 0.0
    assert _get_val({}, "ausente", default=3.0) == 3.0


def test_aggregate_empty_inputs() -> None:
    assert aggregate_molecule_candidates([]) == []
    assert aggregate_molecule_candidates([[], []]) == []


def test_deduplicates_within_and_across_spectra_and_computes_support() -> None:
    spec_1 = [
        {
            "inchikey14": "AAAABBBBCCCCDD",
            "smiles": "CCO",
            "formula": "C2H6O",
            "exact_mass": 46.041865,
            "mass_error_ppm": -2.0,
            "mass_score": 0.96,
            "cosine_score": 0.85,
            "score": 0.88,
            "candidate_rank": 1,
        },
        # Duplicata dentro do mesmo espectro (deve ser ignorada no support_count)
        {
            "inchikey14": "AAAABBBBCCCCDD",
            "smiles": "CCO",
            "formula": "C2H6O",
            "exact_mass": 46.041865,
            "mass_error_ppm": -2.0,
            "mass_score": 0.96,
            "cosine_score": 0.85,
            "score": 0.88,
            "candidate_rank": 2,
        },
        {
            "inchikey14": "EEEEFFFFGGGGHH",
            "smiles": "CC(=O)O",
            "formula": "C2H4O2",
            "exact_mass": 60.021129,
            "mass_error_ppm": 5.0,
            "mass_score": 0.82,
            "cosine_score": 0.70,
            "score": 0.73,
            "candidate_rank": 2,
        },
    ]

    spec_2 = [
        {
            "inchikey14": "AAAABBBBCCCCDD",
            "smiles": "CCO",
            "formula": "C2H6O",
            "exact_mass": 46.041865,
            "mass_error_ppm": 1.0,
            "mass_score": 0.99,
            "cosine_score": 0.92,
            "score": 0.94,
            "candidate_rank": 1,
        },
    ]

    spec_3: list[dict] = []

    pool = aggregate_molecule_candidates([spec_1, spec_2, spec_3], max_pool=10)
    assert len(pool) == 2

    top = pool[0]
    assert top["inchikey14"] == "AAAABBBBCCCCDD"
    assert top["support_count"] == 2.0
    assert top["query_spectra"] == 3.0
    assert math.isclose(top["support_ratio"], 2.0 / 3.0, rel_tol=1e-9)
    assert math.isclose(top["source_scores"]["best_score"], 0.94, rel_tol=1e-9)
    assert math.isclose(top["source_scores"]["mean_score"], (0.88 + 0.94) / 2.0, rel_tol=1e-9)
    assert top["mass_error_ppm"] == 1.0  # menor erro absoluto (|1.0| < |-2.0|)
    assert top["candidate_rank"] == 1.0
    assert top["initial_rank"] == 1.0

    second = pool[1]
    assert second["inchikey14"] == "EEEEFFFFGGGGHH"
    assert second["support_count"] == 1.0
    assert math.isclose(second["support_ratio"], 1.0 / 3.0, rel_tol=1e-9)
    assert second["candidate_rank"] == 2.0


def test_best_ppm_ignores_missing_ppm_and_keeps_lowest_abs_error() -> None:
    spec_1 = [
        {
            "inchikey14": "KEY11111111111",
            "score": 0.50,
            "mass_error_ppm": None,
        }
    ]
    spec_2 = [
        {
            "inchikey14": "KEY11111111111",
            "score": 0.60,
            "mass_error_ppm": -4.5,
        }
    ]
    spec_3 = [
        {
            "inchikey14": "KEY11111111111",
            "score": 0.55,
            "mass_error_ppm": 2.25,
        }
    ]

    pool = aggregate_molecule_candidates([spec_1, spec_2, spec_3])
    assert len(pool) == 1
    assert pool[0]["mass_error_ppm"] == 2.25
    assert pool[0]["support_count"] == 3.0


def test_respects_max_pool_and_skips_empty_inchikey14() -> None:
    hits = [
        {"inchikey14": "", "score": 0.99},
        {"inchikey14": "   ", "score": 0.98},
        {"inchikey14": "MOL00000000001", "score": 0.60},
        {"inchikey14": "MOL00000000002", "score": 0.80},
        {"inchikey14": "MOL00000000003", "score": 0.70},
    ]

    pool = aggregate_molecule_candidates([hits], max_pool=2)
    assert len(pool) == 2
    assert [item["inchikey14"] for item in pool] == [
        "MOL00000000002",
        "MOL00000000003",
    ]
    assert [item["candidate_rank"] for item in pool] == [1.0, 2.0]


def test_tie_breaking_is_deterministic_by_inchikey14() -> None:
    hits = [
        {"inchikey14": "ZZZZZZZZZZZZZZ", "score": 0.80},
        {"inchikey14": "AAAAAAAAAAAAAA", "score": 0.80},
    ]

    pool = aggregate_molecule_candidates([hits])
    assert [item["inchikey14"] for item in pool] == [
        "AAAAAAAAAAAAAA",
        "ZZZZZZZZZZZZZZ",
    ]


def test_preserves_smiles_and_formula_fallback() -> None:
    spec_1 = [
        {
            "inchikey14": "FALLBACKKEY123",
            "smiles": "",
            "formula": "C6H12O6",
            "score": 0.50,
        }
    ]
    spec_2 = [
        {
            "inchikey14": "FALLBACKKEY123",
            "smiles": "C(C1C(C(C(C(O1)O)O)O)O)O",
            "formula": "",
            "score": 0.85,
        }
    ]

    pool = aggregate_molecule_candidates([spec_1, spec_2])
    assert len(pool) == 1
    assert pool[0]["smiles"] == "C(C1C(C(C(C(O1)O)O)O)O)O"
    assert pool[0]["formula"] == "C6H12O6"


if __name__ == "__main__":
    pytest.main([__file__])