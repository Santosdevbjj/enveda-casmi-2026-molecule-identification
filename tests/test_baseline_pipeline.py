from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from casmi import adducts, baseline_pipeline as bp, molecules_ref as mr


def _train_rows() -> pd.DataFrame:
    return pd.DataFrame([
        {"molecule_id": "tr_1", "normalized_smiles": "CCO", "inchikey14": "LFQSCWFLJHTTHZ", "molecular_formula": "C2H6O", "adduct": "[M+H]+", "ionization_mode": "positive", "precursor_mz": 47.049141, "ms2_mzs": [27.0, 31.0], "ms2_normalized_intensities": [0.5, 1.0]},
        {"molecule_id": "tr_2", "normalized_smiles": "c1ccccc1", "inchikey14": "UHOVQNZJYSORNB", "molecular_formula": "C6H6", "adduct": "[M+H]+", "ionization_mode": "positive", "precursor_mz": 79.054226, "ms2_mzs": [51.0, 78.0], "ms2_normalized_intensities": [0.4, 1.0]},
        {"molecule_id": "tr_3", "normalized_smiles": "CC(=O)O", "inchikey14": "QTBSBXVTEAMEQO", "molecular_formula": "C2H4O2", "adduct": "[M+H]+", "ionization_mode": "positive", "precursor_mz": 61.028405, "ms2_mzs": [43.0, 45.0], "ms2_normalized_intensities": [0.8, 1.0]},
    ])


def _reference() -> pd.DataFrame:
    return pd.DataFrame([
        {"inchikey14": "LFQSCWFLJHTTHZ", "smiles": "CCO", "exact_mass": 46.041865},
        {"inchikey14": "UHOVQNZJYSORNB", "smiles": "c1ccccc1", "exact_mass": 78.046950},
        {"inchikey14": "QTBSBXVTEAMEQO", "smiles": "CC(=O)O", "exact_mass": 60.021129},
    ])


def test_canonicalize_tautomer_and_key14() -> None:
    smi, key, formula, mass = mr.canonicalize_tautomer_and_key14("CCO")
    assert smi and len(key) == 14 and formula == "C2H6O"
    assert mass is not None and mass == pytest.approx(46.041865, rel=1e-4)
    assert mr.canonicalize_tautomer_and_key14("INVALID_SMILES_@@@") == ("", "", "", None)
    assert mr.canonicalize_tautomer_and_key14(None) == ("", "", "", None)


def test_build_molecules_ref_deduplicates_by_tautomer_inchikey14(tmp_path: Path) -> None:
    source, output = tmp_path / "train.parquet", tmp_path / "ref.parquet"
    pd.DataFrame([
        {"normalized_smiles": "CCO", "inchikey14": "LFQSCWFLJHTTHZ", "molecular_formula": "C2H6O"},
        {"normalized_smiles": "OCC", "inchikey14": "LFQSCWFLJHTTHZ", "molecular_formula": "C2H6O"},
        {"normalized_smiles": "c1ccccc1", "inchikey14": "UHOVQNZJYSORNB", "molecular_formula": "C6H6"},
    ]).to_parquet(source, index=False)
    result = mr.build_molecules_ref(source, output, batch_size=2)
    assert output.is_file() and len(result) == 2
    assert set(result.inchikey14) == {"LFQSCWFLJHTTHZ", "UHOVQNZJYSORNB"}


def test_adduct_neutral_mass_and_ppm_window() -> None:
    neutral = adducts.precursor_mz_to_neutral_mass(47.049141, adduct="[M+H]+")
    assert neutral == pytest.approx(46.041865, abs=1e-4)
    low, high = adducts.ppm_mass_window(100.0, 10.0)
    assert low < 100 < high
    assert high - low == pytest.approx(0.002)
    assert adducts.mass_error_ppm(100.001, 100.0) == pytest.approx(10.0)


def test_sparse_feature_vector_matches_expected_shape_and_norm() -> None:
    vector = bp.spectrum_to_feature_vector([27, 31], [0.5, 1.0], 47.049141)
    assert vector.shape == (bp.FEATURE_DIM,)
    assert vector.dtype == np.float32
    assert np.linalg.norm(vector) == pytest.approx(1.0)
    indices, values = bp._spectrum_sparse_components([27, 31], [0.5, 1.0], 47.049141)
    assert np.array_equal(vector[indices], values)
    assert np.count_nonzero(vector) == len(indices)


def test_index_profiles_are_sparse_and_scores_are_bounded() -> None:
    index = bp.SpectrumReferenceIndex.from_train_dataframe(_train_rows(), ref_df=_reference())
    assert index.profiles
    assert all(isinstance(value, bp.SparseProfile) for value in index.profiles.values())
    ranked = index.rank_for_spectrum(precursor_mz=47.049141, adduct="[M+H]+", ionization_mode="positive", ms2_mzs=[27, 31], ms2_intensities=[0.5, 1.0])
    assert ranked
    assert all(0 <= score <= 1.1 for _, _, score in ranked)


def test_peak_pool_is_bounded_to_top_n() -> None:
    frame = pd.DataFrame([{"normalized_smiles": "CCO", "ms2_mzs": list(range(10, 210)), "ms2_normalized_intensities": list(range(1, 201)), "precursor_mz": 250.0}])
    index = bp.SpectrumReferenceIndex.from_train_dataframe(frame, max_ref_peaks_per_mol=12)
    assert len(index.ref_peaks[next(iter(index.ref_peaks))][0]) <= 12


def test_group_split_has_no_identity_overlap_and_rejects_missing_keys() -> None:
    frame = _train_rows()
    train, valid = bp.split_train_by_inchikey14(frame, test_size=0.34, random_state=42)
    assert set(train.inchikey14).isdisjoint(set(valid.inchikey14))
    bad = frame.copy()
    bad.loc[0, "inchikey14"] = None
    with pytest.raises(ValueError, match="ausentes ou vazios"):
        bp.split_train_by_inchikey14(bad)


@pytest.mark.parametrize("bad", [0, -1, 1.5, True, None])
def test_mrr_rejects_invalid_k(bad: object) -> None:
    with pytest.raises(ValueError):
        bp.compute_mrr_at_k({}, {"m": "KEY"}, k=bad)  # type: ignore[arg-type]


def test_mrr_calculation() -> None:
    assert bp.compute_mrr_at_k({"a": ["x", "target"], "b": ["target"]}, {"a": "target", "b": "target"}) == pytest.approx(0.75)
    assert bp.compute_mrr_at_k({}, {}) == 0.0


def test_deduplicate_candidates_by_canonical_key() -> None:
    result = bp.deduplicate_candidates_by_key14([
        ("CCO", "wrong-key", 0.9), ("OCC", "same-key", 0.8), ("c1ccccc1", "benzene", 0.7),
    ], max_candidates=25)
    assert len(result) == 2
    assert result[0][1] == "LFQSCWFLJHTTHZ"


def test_deduplicate_rejects_bad_limit_and_handles_zero() -> None:
    assert bp.deduplicate_candidates_by_key14([], max_candidates=0) == []
    with pytest.raises(ValueError):
        bp.deduplicate_candidates_by_key14([], max_candidates=-1)


def test_rank_returns_empty_without_valid_precursor_or_mass_match() -> None:
    index = bp.SpectrumReferenceIndex(_reference(), {})
    assert index.rank_for_spectrum(precursor_mz=None) == []
    assert index.rank_for_spectrum(precursor_mz=900.0, adduct="[M+H]+") == []


def test_submission_aligns_sample_and_does_not_add_arbitrary_fallback() -> None:
    index = bp.SpectrumReferenceIndex.from_train_dataframe(_train_rows(), ref_df=_reference())
    test = pd.DataFrame([{"molecule_id": "q1", "precursor_mz": 47.049141, "adduct": "[M+H]+", "ionization_mode": "positive", "ms2_mzs": [27, 31], "ms2_normalized_intensities": [0.5, 1.0]}])
    sample = pd.DataFrame([{"molecule_id": "q1"}, {"molecule_id": "q2"}])
    result = bp.build_submission_dataframe(test, sample, index, top_k=25)
    assert list(result.columns) == ["molecule_id", "smiles"]
    assert result.molecule_id.tolist() == ["q1", "q2"]
    assert result.loc[1, "smiles"] == ""
    assert len(result.loc[0, "smiles"].split(";")) <= 25


def test_submission_rejects_duplicate_or_unexpected_ids() -> None:
    index = bp.SpectrumReferenceIndex(_reference(), {})
    with pytest.raises(ValueError, match="duplicado"):
        bp.build_submission_dataframe(pd.DataFrame(columns=["molecule_id"]), pd.DataFrame({"molecule_id": ["x", "x"]}), index)
    with pytest.raises(ValueError, match="ausente"):
        bp.build_submission_dataframe(pd.DataFrame({"molecule_id": ["y"]}), pd.DataFrame({"molecule_id": ["x"]}), index)


def test_submission_rejects_negative_top_k() -> None:
    index = bp.SpectrumReferenceIndex(_reference(), {})
    with pytest.raises(ValueError):
        bp.build_submission_dataframe(pd.DataFrame({"molecule_id": ["q"]}), pd.DataFrame({"molecule_id": ["q"]}), index, top_k=-1)


def test_from_train_parquet_reads_all_row_groups(tmp_path: Path) -> None:
    frame = _train_rows()
    path = tmp_path / "multi.parquet"
    writer = pq.ParquetWriter(path, pa.Table.from_pandas(frame.iloc[:1], preserve_index=False).schema)
    try:
        writer.write_table(pa.Table.from_pandas(frame.iloc[:1], preserve_index=False))
        writer.write_table(pa.Table.from_pandas(frame.iloc[1:], preserve_index=False))
    finally:
        writer.close()
    index = bp.SpectrumReferenceIndex.from_train_parquet(path, ref_df=_reference(), batch_size=2)
    assert len(index.profiles) == 3
    assert set(index.profiles) == set(_reference().inchikey14)


def test_atomic_csv_write_preserves_valid_output(tmp_path: Path) -> None:
    target = tmp_path / "nested" / "submission.csv"
    frame = pd.DataFrame({"molecule_id": ["q"], "smiles": ["CCO"]})
    bp._atomic_write_csv(frame, target)
    assert pd.read_csv(target).equals(frame)
    assert not list(target.parent.glob("*.tmp"))


def test_run_baseline_from_files_end_to_end(tmp_path: Path) -> None:
    train_path, test_path = tmp_path / "train.parquet", tmp_path / "test.parquet"
    sample_path, ref_path, output = tmp_path / "sample.csv", tmp_path / "ref.parquet", tmp_path / "out.csv"
    _train_rows().to_parquet(train_path, index=False)
    pd.DataFrame([{"molecule_id": "q1", "precursor_mz": 47.049141, "adduct": "[M+H]+", "ionization_mode": "positive", "ms2_mzs": [27.0, 31.0], "ms2_normalized_intensities": [0.5, 1.0]}]).to_parquet(test_path, index=False)
    pd.DataFrame({"molecule_id": ["q1"]}).to_csv(sample_path, index=False)
    _reference().to_parquet(ref_path, index=False)
    result = bp.run_baseline_from_files(train_parquet=train_path, test_parquet=test_path, sample_submission_csv=sample_path, ref_parquet=ref_path, submission_out=output, batch_size=2)
    assert output.is_file()
    assert result["submission_rows"] == 1
    assert result["val_mrr_at_25"] is None
    assert result["profiled_molecules"] == 3
    assert pd.read_csv(output).molecule_id.tolist() == ["q1"]