from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from casmi.baseline_pipeline import spectrum_to_feature_vector
from casmi.models.ranker import CandidateRanker
from casmi.pipeline import ranker_workflow as rw
from casmi.pipeline.candidates import Candidate
from casmi.retrieval_index import RetrievalIndex


def _make_fake_index() -> RetrievalIndex:
    """Cria um RetrievalIndex sintético com 3 moléculas distintas e vetores ortogonais."""
    vectors = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
        ],
        dtype=np.float32,
    )
    metadata = pd.DataFrame(
        {
            "inchikey14": [
                "AAAAAAAAAAAAAA",
                "BBBBBBBBBBBBBB",
                "CCCCCCCCCCCCCC",
            ],
            "normalized_smiles": [
                "CCO",
                "CCN",
                "CC(=O)O",
            ],
            "exact_mass": [46.041865, 45.057849, 60.021129],
            "precursor_mz": [47.049141, 46.065125, 61.028405],
            "adduct": ["[M+H]+", "[M+H]+", "[M+H]+"],
        }
    )
    return RetrievalIndex(vectors=vectors, metadata=metadata)


def _make_ref_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "inchikey14": [
                "AAAAAAAAAAAAAA",
                "BBBBBBBBBBBBBB",
                "CCCCCCCCCCCCCC",
                "DDDDDDDDDDDDDD",
            ],
            "smiles": [
                "CCO",
                "CCN",
                "CC(=O)O",
                "c1ccccc1",
            ],
            "exact_mass": [46.041865, 45.057849, 60.021129, 78.046950],
        }
    )


def test_spectrum_entropy_edge_cases() -> None:
    assert rw._spectrum_entropy(None, None) == 0.0
    assert rw._spectrum_entropy([100.0], [1.0]) == 0.0
    assert rw._spectrum_entropy([100.0, 200.0], [0.0, 0.0]) == 0.0

    uniform_ent = rw._spectrum_entropy([100.0, 150.0, 200.0, 250.0], [10.0, 10.0, 10.0, 10.0])
    peaked_ent = rw._spectrum_entropy([100.0, 150.0, 200.0, 250.0], [100.0, 0.1, 0.1, 0.1])

    assert 0.0 <= peaked_ent < uniform_ent <= 1.0
    assert math.isclose(uniform_ent, 1.0, rel_tol=1e-6)


def test_build_molecule_candidates_invalid_args() -> None:
    idx = _make_fake_index()
    with pytest.raises(ValueError):
        rw.build_molecule_candidates(pd.DataFrame(), idx, max_candidates=0)
    with pytest.raises(ValueError):
        rw.build_molecule_candidates(pd.DataFrame(), idx, hits_per_spectrum=0)


def test_build_molecule_candidates_empty_and_multi_spectrum(monkeypatch: pytest.MonkeyPatch) -> None:
    idx = _make_fake_index()
    assert rw.build_molecule_candidates(pd.DataFrame(), idx) == []

    def fake_search(self: RetrievalIndex, **kwargs: object) -> list[dict[str, object]]:
        pmz = float(kwargs["precursor_mz"])  # type: ignore[arg-type]
        if pmz < 50.0:
            return [
                {
                    "inchikey14": "AAAAAAAAAAAAAA",
                    "smiles": "CCO",
                    "exact_mass": 46.041865,
                    "mass_error_ppm": 1.0,
                    "mass_score": 0.99,
                    "cosine_score": 0.95,
                    "score": 0.96,
                },
                {
                    "inchikey14": "BBBBBBBBBBBBBB",
                    "smiles": "CCN",
                    "exact_mass": 45.057849,
                    "mass_error_ppm": 5.0,
                    "mass_score": 0.80,
                    "cosine_score": 0.60,
                    "score": 0.65,
                },
            ]
        return [
            {
                "inchikey14": "AAAAAAAAAAAAAA",
                "smiles": "CCO",
                "exact_mass": 46.041865,
                "mass_error_ppm": 1.5,
                "mass_score": 0.98,
                "cosine_score": 0.90,
                "score": 0.92,
            },
            {
                "inchikey14": "CCCCCCCCCCCCCC",
                "smiles": "CC(=O)O",
                "exact_mass": 60.021129,
                "mass_error_ppm": 2.0,
                "mass_score": 0.95,
                "cosine_score": 0.85,
                "score": 0.88,
            },
        ]

    monkeypatch.setattr(RetrievalIndex, "search_spectrum", fake_search)

    mol_df = pd.DataFrame(
        {
            "molecule_id": ["MOL_1", "MOL_1"],
            "precursor_mz": [47.049141, 47.049141],
            "base_peak_intensity": [5000.0, 4000.0],
            "adduct": ["[M+H]+", "[M+H]+"],
            "ionization_mode": ["positive", "positive"],
            "ms2_mzs": [[47.05, 29.04], [47.05, 31.02]],
            "ms2_normalized_intensities": [[1.0, 0.5], [1.0, 0.4]],
        }
    )

    cands = rw.build_molecule_candidates(mol_df, idx, max_candidates=2)
    assert len(cands) == 2
    assert all(isinstance(c, Candidate) for c in cands)
    keys = [c.inchikey14 for c in cands]
    assert len(keys) == len(set(keys))
    assert cands[0].inchikey14 == "AAAAAAAAAAAAAA"
    assert cands[0].features["query_spectra"] == 2.0
    assert cands[0].features["support_count"] == 2.0
    assert math.isclose(cands[0].features["support_ratio"], 1.0)
    assert cands[0].final_score >= cands[1].final_score


def test_build_training_table_labels_and_columns(monkeypatch: pytest.MonkeyPatch) -> None:
    idx = _make_fake_index()

    def fake_search(self: RetrievalIndex, **kwargs: object) -> list[dict[str, object]]:
        return [
            {
                "inchikey14": "AAAAAAAAAAAAAA",
                "smiles": "CCO",
                "exact_mass": 46.041865,
                "mass_error_ppm": 0.5,
                "mass_score": 1.0,
                "cosine_score": 0.99,
                "score": 0.99,
            },
            {
                "inchikey14": "BBBBBBBBBBBBBB",
                "smiles": "CCN",
                "exact_mass": 45.057849,
                "mass_error_ppm": 12.0,
                "mass_score": 0.4,
                "cosine_score": 0.3,
                "score": 0.32,
            },
        ]

    monkeypatch.setattr(RetrievalIndex, "search_spectrum", fake_search)

    g1 = pd.DataFrame(
        {
            "molecule_id": ["M1"],
            "inchikey14": ["AAAAAAAAAAAAAA"],
            "precursor_mz": [47.049141],
            "adduct": ["[M+H]+"],
            "ms2_mzs": [[47.05, 29.04]],
            "ms2_normalized_intensities": [[1.0, 0.5]],
        }
    )
    g2 = pd.DataFrame(
        {
            "molecule_id": ["M2"],
            "inchikey14": ["BBBBBBBBBBBBBB"],
            "precursor_mz": [46.065125],
            "adduct": ["[M+H]+"],
            "ms2_mzs": [[46.07, 30.03]],
            "ms2_normalized_intensities": [[1.0, 0.6]],
        }
    )

    table = rw.build_training_table(
        [("M1", "AAAAAAAAAAAAAA", g1), ("M2", "BBBBBBBBBBBBBB", g2)],
        idx,
        max_candidates=10,
    )
    assert not table.empty
    for col in ["query_id", "inchikey14", "smiles", "rrf_score", *rw.RANKER_FEATURE_NAMES, "is_correct"]:
        assert col in table.columns
    assert set(table["is_correct"].unique()).issubset({0, 1})
    assert table["is_correct"].sum() == 2


def test_train_and_evaluate_ranker_end_to_end(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(rw, "spectrum_to_feature_vector", spectrum_to_feature_vector, raising=False)

    def fake_search(self: RetrievalIndex, **kwargs: object) -> list[dict[str, object]]:
        pmz = float(kwargs["precursor_mz"])  # type: ignore[arg-type]
        if pmz < 46.5:
            return [
                {
                    "inchikey14": "BBBBBBBBBBBBBB",
                    "smiles": "CCN",
                    "exact_mass": 45.057849,
                    "mass_error_ppm": 0.5,
                    "mass_score": 0.99,
                    "cosine_score": 0.95,
                    "score": 0.96,
                },
                {
                    "inchikey14": "AAAAAAAAAAAAAA",
                    "smiles": "CCO",
                    "exact_mass": 46.041865,
                    "mass_error_ppm": 8.0,
                    "mass_score": 0.70,
                    "cosine_score": 0.50,
                    "score": 0.55,
                },
            ]
        return [
            {
                "inchikey14": "AAAAAAAAAAAAAA",
                "smiles": "CCO",
                "exact_mass": 46.041865,
                "mass_error_ppm": 0.5,
                "mass_score": 0.99,
                "cosine_score": 0.95,
                "score": 0.96,
            },
            {
                "inchikey14": "BBBBBBBBBBBBBB",
                "smiles": "CCN",
                "exact_mass": 45.057849,
                "mass_error_ppm": 8.0,
                "mass_score": 0.70,
                "cosine_score": 0.50,
                "score": 0.55,
            },
        ]

    monkeypatch.setattr(RetrievalIndex, "search_spectrum", fake_search)

    ref_df = _make_ref_df()
    rows = []
    for idx_m, (mid, key14, pmz, mz_peak) in enumerate(
        [
            ("TR_1", "AAAAAAAAAAAAAA", 47.049141, 29.04),
            ("TR_2", "BBBBBBBBBBBBBB", 46.065125, 30.03),
            ("TR_3", "CCCCCCCCCCCCCC", 61.028405, 43.02),
            ("VA_1", "AAAAAAAAAAAAAA", 47.049141, 29.04),
            ("VA_2", "BBBBBBBBBBBBBB", 46.065125, 30.03),
        ]
    ):
        rows.append(
            {
                "molecule_id": mid,
                "inchikey14": key14,
                "precursor_mz": pmz,
                "base_peak_intensity": 1000.0 + idx_m * 100.0,
                "adduct": "[M+H]+",
                "ionization_mode": "positive",
                "ms2_mzs": [pmz, mz_peak],
                "ms2_normalized_intensities": [1.0, 0.7],
            }
        )

    df = pd.DataFrame(rows)
    train_df = df[df["molecule_id"].str.startswith("TR_")].copy()
    val_df = df[df["molecule_id"].str.startswith("VA_")].copy()

    res = rw.train_and_evaluate_ranker(
        train_df, val_df, ref_df, max_candidates=10, top_k=25, random_state=42
    )
    assert res["val_molecules"] == 2
    assert 0.0 <= res["mrr_at_25_rrf"] <= 1.0
    assert 0.0 <= res["mrr_at_25_ranker"] <= 1.0
    assert res["ranker"] is not None


def test_generate_submission_with_ranker_creates_valid_csv(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    idx = _make_fake_index()
    ref_df = _make_ref_df()

    def fake_search(self: RetrievalIndex, **kwargs: object) -> list[dict[str, object]]:
        return [
            {
                "inchikey14": "BBBBBBBBBBBBBB",
                "smiles": "CCN",
                "exact_mass": 45.057849,
                "mass_error_ppm": 2.0,
                "mass_score": 0.9,
                "cosine_score": 0.85,
                "score": 0.86,
            }
        ]

    monkeypatch.setattr(RetrievalIndex, "search_spectrum", fake_search)

    unfitted_ranker = CandidateRanker.create(rw.RANKER_FEATURE_NAMES)
    sample_sub = pd.DataFrame({"molecule_id": ["TEST_MOL_2", "TEST_MOL_1"]})

    test_df = pd.DataFrame(
        {
            "molecule_id": ["TEST_MOL_1", "TEST_MOL_1", "TEST_MOL_2"],
            "precursor_mz": [47.049141, 47.049141, 61.028405],
            "adduct": ["[M+H]+", "[M+H]+", "[M+H]+"],
            "ms2_mzs": [[47.05, 29.04], [47.05, 31.02], [61.03, 43.02]],
            "ms2_normalized_intensities": [[1.0, 0.5], [1.0, 0.4], [1.0, 0.6]],
        }
    )

    out_csv = tmp_path / "submission.csv"
    sub_df = rw.generate_submission_with_ranker(
        test_df=test_df,
        index=idx,
        ref_df=ref_df,
        ranker=unfitted_ranker,
        sample_submission_df=sample_sub,
        output_csv=out_csv,
        max_candidates=10,
        top_k=25,
    )

    assert out_csv.is_file()
    assert list(sub_df.columns) == ["molecule_id", "smiles"]
    assert len(sub_df) == 2
    assert sub_df["molecule_id"].tolist() == ["TEST_MOL_2", "TEST_MOL_1"]
    assert not sub_df.isna().any().any()

    for _, row in sub_df.iterrows():
        preds = [p for p in str(row["smiles"]).split(";") if p]
        assert 1 <= len(preds) <= 25
        assert len(preds) == len(set(preds))