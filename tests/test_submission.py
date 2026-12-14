
from __future__ import annotations

import pandas as pd
import pytest
from rdkit import Chem

from casmi import baseline_pipeline as bp
from casmi.baseline_pipeline import SpectrumReferenceIndex


def _make_reference_index() -> SpectrumReferenceIndex:
    """Cria um índice sintético com três moléculas distintas."""

    ref_df = pd.DataFrame(
        [
            {
                "inchikey14": "LFQSCWFLJHTTHZ",
                "smiles": "CCO",
                "exact_mass": 46.041865,
            },
            {
                "inchikey14": "OXNIZRBMCRLCAL",
                "smiles": "CCN",
                "exact_mass": 45.057849,
            },
            {
                "inchikey14": "QTBSBXVTEAMEQO",
                "smiles": "CC(=O)O",
                "exact_mass": 60.021129,
            },
        ]
    )

    # normalized_smiles é necessário porque o acumulador
    # canonicaliza as estruturas para gerar os perfis espectrais.
    train_df = pd.DataFrame(
        [
            {
                "inchikey14": "LFQSCWFLJHTTHZ",
                "normalized_smiles": "CCO",
                "precursor_mz": 47.049141,
                "adduct": "[M+H]+",
                "ionization_mode": "positive",
                "ms2_mzs": [47.05, 29.04],
                "ms2_normalized_intensities": [1.0, 0.6],
            },
            {
                "inchikey14": "OXNIZRBMCRLCAL",
                "normalized_smiles": "CCN",
                "precursor_mz": 46.065125,
                "adduct": "[M+H]+",
                "ionization_mode": "positive",
                "ms2_mzs": [46.07, 30.03],
                "ms2_normalized_intensities": [1.0, 0.5],
            },
            {
                "inchikey14": "QTBSBXVTEAMEQO",
                "normalized_smiles": "CC(=O)O",
                "precursor_mz": 61.028405,
                "adduct": "[M+H]+",
                "ionization_mode": "positive",
                "ms2_mzs": [61.03, 43.02],
                "ms2_normalized_intensities": [1.0, 0.7],
            },
        ]
    )

    return SpectrumReferenceIndex.from_train_dataframe(
        train_df,
        ref_df=ref_df,
    )


def _make_test_dataframe(
    molecule_id: str = "Q_TEST",
) -> pd.DataFrame:
    """Cria um espectro sintético correspondente ao etanol."""

    return pd.DataFrame(
        [
            {
                "molecule_id": molecule_id,
                "precursor_mz": 47.049141,
                "adduct": "[M+H]+",
                "ionization_mode": "positive",
                "ms2_mzs": [47.05, 29.04],
                "ms2_normalized_intensities": [1.0, 0.6],
            }
        ]
    )


def _make_sample_submission(
    molecule_id: str = "Q_TEST",
) -> pd.DataFrame:
    """Cria uma submissão de referência com um identificador."""

    return pd.DataFrame(
        [
            {
                "molecule_id": molecule_id,
                "smiles": "CCO",
            }
        ]
    )


def _extract_candidates(value: object) -> list[str]:
    """Extrai candidatos SMILES separados por ponto e vírgula."""

    if pd.isna(value):
        return []

    return [
        token.strip()
        for token in str(value).split(";")
        if token.strip()
    ]


def test_submission_columns_and_molecule_alignment() -> None:
    idx = _make_reference_index()

    test_df = pd.DataFrame(
        [
            {
                "molecule_id": "Q_001",
                "precursor_mz": 47.049141,
                "adduct": "[M+H]+",
                "ionization_mode": "positive",
                "ms2_mzs": [47.05, 29.04],
                "ms2_normalized_intensities": [1.0, 0.6],
            },
            {
                "molecule_id": "Q_002",
                "precursor_mz": 61.028405,
                "adduct": "[M+H]+",
                "ionization_mode": "positive",
                "ms2_mzs": [61.03, 43.02],
                "ms2_normalized_intensities": [1.0, 0.7],
            },
        ]
    )

    sample_sub = pd.DataFrame(
        [
            {"molecule_id": "Q_002", "smiles": "CCO"},
            {"molecule_id": "Q_001", "smiles": "CCO"},
        ]
    )

    sub_df = bp.build_submission_dataframe(
        test_df,
        sample_sub,
        idx,
        top_k=25,
    )

    assert list(sub_df.columns) == ["molecule_id", "smiles"]
    assert len(sub_df) == len(sample_sub)

    # A ordem da submissão deve seguir sample_submission.
    assert sub_df["molecule_id"].tolist() == ["Q_002", "Q_001"]

    assert sub_df["molecule_id"].is_unique
    assert not sub_df.isna().any().any()


def test_submission_candidate_count_and_valid_smiles() -> None:
    idx = _make_reference_index()
    test_df = _make_test_dataframe("Q_100")
    sample_sub = _make_sample_submission("Q_100")

    sub_df = bp.build_submission_dataframe(
        test_df,
        sample_sub,
        idx,
        top_k=25,
    )

    candidates = _extract_candidates(sub_df["smiles"].iloc[0])

    assert 1 <= len(candidates) <= 25

    for smiles in candidates:
        mol = Chem.MolFromSmiles(smiles)

        assert mol is not None, (
            f"SMILES inválido encontrado na submissão: {smiles}"
        )


def test_submission_enforces_top_k_cap_above_25() -> None:
    idx = _make_reference_index()
    test_df = _make_test_dataframe("Q_CAP")
    sample_sub = _make_sample_submission("Q_CAP")

    sub_df = bp.build_submission_dataframe(
        test_df,
        sample_sub,
        idx,
        top_k=40,
    )

    candidates = _extract_candidates(sub_df["smiles"].iloc[0])

    assert len(candidates) <= 25


def test_submission_deduplicates_identical_inchikey14() -> None:
    idx = _make_reference_index()
    test_df = _make_test_dataframe("Q_DEDUP")
    sample_sub = _make_sample_submission("Q_DEDUP")

    sub_df = bp.build_submission_dataframe(
        test_df,
        sample_sub,
        idx,
        top_k=25,
    )

    candidates = _extract_candidates(sub_df["smiles"].iloc[0])

    keys14 = []

    for smiles in candidates:
        mol = Chem.MolFromSmiles(smiles)

        assert mol is not None, (
            f"SMILES inválido encontrado: {smiles}"
        )

        inchikey_full = Chem.MolToInchiKey(mol)

        assert inchikey_full, (
            f"Não foi possível gerar InChIKey para: {smiles}"
        )

        keys14.append(inchikey_full.split("-")[0])

    assert len(keys14) == len(set(keys14))


@pytest.mark.parametrize("bad_top_k", [-1, -5])
def test_submission_rejects_negative_top_k(
    bad_top_k: int,
) -> None:
    idx = _make_reference_index()
    test_df = _make_test_dataframe("Q_ERR")
    sample_sub = _make_sample_submission("Q_ERR")

    with pytest.raises(ValueError):
        bp.build_submission_dataframe(
            test_df,
            sample_sub,
            idx,
            top_k=bad_top_k,
        )


def test_submission_handles_zero_top_k_safely() -> None:
    idx = _make_reference_index()
    test_df = _make_test_dataframe("Q_ZERO")
    sample_sub = _make_sample_submission("Q_ZERO")

    sub_df = bp.build_submission_dataframe(
        test_df,
        sample_sub,
        idx,
        top_k=0,
    )

    assert list(sub_df.columns) == ["molecule_id", "smiles"]
    assert len(sub_df) == 1
    assert sub_df["molecule_id"].iloc[0] == "Q_ZERO"

    candidates = _extract_candidates(sub_df["smiles"].iloc[0])

    assert len(candidates) == 0
