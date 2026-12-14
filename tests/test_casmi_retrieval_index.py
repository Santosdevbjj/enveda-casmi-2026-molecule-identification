from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import casmi.retrieval_index as retrieval_module
from casmi.retrieval_index import RetrievalIndex, _estimate_neutral_mass


def make_metadata(
    keys: list[str],
    *,
    masses: list[float] | None = None,
    smiles: list[str] | None = None,
) -> pd.DataFrame:
    data: dict[str, list[object]] = {"inchikey14": list(keys)}
    if masses is not None:
        data["exact_mass"] = list(masses)
    if smiles is not None:
        data["normalized_smiles"] = list(smiles)
    return pd.DataFrame(data)


def make_index(
    vectors: np.ndarray | None = None,
    metadata: pd.DataFrame | None = None,
) -> RetrievalIndex:
    if vectors is None:
        vectors = np.array([[1.0, 0.0]], dtype=np.float32)
    if metadata is None:
        metadata = make_metadata(["A"], smiles=["CC"])
    return RetrievalIndex(vectors, metadata)


def patch_query_vector(monkeypatch: pytest.MonkeyPatch, vector: list[float] | None = None) -> None:
    values = np.asarray([1.0, 0.0] if vector is None else vector, dtype=np.float32)
    monkeypatch.setattr(
        retrieval_module,
        "spectrum_to_feature_vector",
        lambda *args, **kwargs: values.copy(),
    )


def test_constructor_stores_float32_data_and_metadata_copy() -> None:
    vectors = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float64)
    metadata = make_metadata(["A", "B"])
    index = RetrievalIndex(vectors, metadata)
    assert index.vectors.shape == (2, 2)
    assert index.vectors.dtype == np.float32
    assert len(index.metadata) == 2
    metadata.loc[0, "inchikey14"] = "CHANGED"
    assert index.metadata.loc[0, "inchikey14"] == "A"


def test_constructor_preserves_float32_memmap_backing(tmp_path: Path) -> None:
    path = tmp_path / "vectors.dat"
    mapped = np.memmap(path, dtype=np.float32, mode="w+", shape=(2, 2))
    mapped[:] = [[1.0, 0.0], [0.0, 1.0]]
    index = RetrievalIndex(mapped, make_metadata(["A", "B"]))
    assert index.vectors.dtype == np.float32
    assert np.shares_memory(index.vectors, mapped)
    assert index._find_memmap_owner(index.vectors) is mapped
    mapped._mmap.close()


def test_constructor_resets_metadata_index() -> None:
    metadata = make_metadata(["A", "B"])
    metadata.index = [10, 20]
    index = RetrievalIndex(np.eye(2, dtype=np.float32), metadata)
    assert index.metadata.index.tolist() == [0, 1]


@pytest.mark.parametrize(
    ("vectors", "metadata", "exception"),
    [
        ([[1.0]], make_metadata(["A"]), TypeError),
        (np.array([[1.0]], dtype=np.float32), [], TypeError),
        (np.array([[1.0], [2.0]], dtype=np.float32), make_metadata(["A"]), ValueError),
        (np.array([1.0, 2.0], dtype=np.float32), make_metadata(["A"]), ValueError),
        (np.array([["a", "b"]]), make_metadata(["A"]), TypeError),
        (np.array([[1 + 2j]], dtype=np.complex64), make_metadata(["A"]), TypeError),
        (np.empty((1, 0), dtype=np.float32), make_metadata(["A"]), ValueError),
    ],
)
def test_constructor_rejects_invalid_inputs(
    vectors: object,
    metadata: object,
    exception: type[Exception],
) -> None:
    with pytest.raises(exception):
        RetrievalIndex(vectors, metadata)  # type: ignore[arg-type]


@pytest.mark.parametrize("invalid_value", [np.nan, np.inf, -np.inf, 1e100])
def test_constructor_rejects_invalid_float32_values_without_runtime_warning(
    invalid_value: float,
) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        with pytest.raises(ValueError):
            RetrievalIndex(
                np.array([[1.0, invalid_value]], dtype=np.float64),
                make_metadata(["A"]),
            )


def test_constructor_accepts_float32_maximum() -> None:
    maximum = np.finfo(np.float32).max
    index = RetrievalIndex(np.array([[maximum]], dtype=np.float64), make_metadata(["A"]))
    assert index.vectors[0, 0] == np.float32(maximum)
    assert np.isfinite(index.vectors).all()


def test_constructor_accepts_empty_index() -> None:
    index = RetrievalIndex(np.empty((0, 3), dtype=np.float32), pd.DataFrame())
    assert index.vectors.shape == (0, 3)
    assert len(index.metadata) == 0
    assert index._row_norms.size == 0
    assert index._sorted_masses.size == 0


def test_constructor_calculates_row_norms_and_handles_zero_vector() -> None:
    index = RetrievalIndex(
        np.array([[3.0, 4.0], [0.0, 0.0]], dtype=np.float32),
        make_metadata(["A", "B"]),
    )
    np.testing.assert_allclose(index._row_norms, [5.0, 1.0])


def test_constructor_calculates_large_norm_without_float32_overflow() -> None:
    index = RetrievalIndex(
        np.array([[3e38, 3e38]], dtype=np.float32),
        make_metadata(["A"]),
    )
    assert np.isfinite(index._row_norms).all()
    assert index._row_norms[0] > np.finfo(np.float32).max


@pytest.mark.parametrize("value", [None, True, 0.0, -1.0, float("nan"), float("inf"), "bad"])
def test_estimate_neutral_mass_rejects_invalid_values(value: object) -> None:
    assert _estimate_neutral_mass(value) is None  # type: ignore[arg-type]


def test_estimate_neutral_mass_uses_known_positive_adduct() -> None:
    result = _estimate_neutral_mass(101.007276, adduct="[M+H]+", ionization_mode="positive")
    assert result == pytest.approx(100.0, abs=1e-5)


def test_estimate_neutral_mass_uses_known_negative_adduct() -> None:
    result = _estimate_neutral_mass(98.992724, adduct="[M-H]-", ionization_mode="negative")
    assert result == pytest.approx(100.0, abs=1e-5)


def test_estimate_neutral_mass_supports_sodium_adduct() -> None:
    result = _estimate_neutral_mass(100.0, adduct="[M+Na]+", ionization_mode="positive")
    assert result == pytest.approx(77.010230718, abs=1e-9)


def test_constructor_prefers_valid_exact_mass() -> None:
    index = RetrievalIndex(
        np.array([[1.0, 0.0]], dtype=np.float32),
        pd.DataFrame(
            {
                "inchikey14": ["A"],
                "exact_mass": [123.456],
                "precursor_mz": [999.0],
                "adduct": ["[M+H]+"],
            }
        ),
    )
    assert index.item_masses[0] == pytest.approx(123.456)


def test_constructor_falls_back_to_precursor_and_adduct_when_exact_mass_invalid() -> None:
    index = RetrievalIndex(
        np.array([[1.0, 0.0]], dtype=np.float32),
        pd.DataFrame(
            {
                "inchikey14": ["A"],
                "exact_mass": [np.nan],
                "precursor_mz": [101.007276],
                "adduct": ["[M+H]+"],
                "ionization_mode": ["positive"],
            }
        ),
    )
    assert index.item_masses[0] == pytest.approx(100.0, abs=1e-5)


def test_constructor_sorts_only_valid_masses_stably() -> None:
    index = RetrievalIndex(
        np.eye(4, dtype=np.float32),
        pd.DataFrame({"inchikey14": list("ABCD"), "exact_mass": [300.0, 100.0, np.nan, 100.0]}),
    )
    np.testing.assert_allclose(index._sorted_masses, [100.0, 100.0, 300.0])
    assert index._sorted_indices.tolist() == [1, 3, 0]


def test_search_returns_empty_for_empty_index() -> None:
    index = RetrievalIndex(np.empty((0, 3), dtype=np.float32), pd.DataFrame())
    assert index.search_spectrum(precursor_mz=100.0, top_k=10) == []


@pytest.mark.parametrize("value", [0, -1, True, 1.5, None])
def test_search_rejects_invalid_top_k(value: object) -> None:
    index = make_index()
    with pytest.raises(ValueError):
        index.search_spectrum(precursor_mz=None, top_k=value)  # type: ignore[arg-type]


def test_search_rejects_empty_or_invalid_ppm_tolerances() -> None:
    index = make_index()
    with pytest.raises(ValueError):
        index.search_spectrum(precursor_mz=100.0, ppm_tolerances=())
    for value in [0, -1, float("nan"), float("inf"), True, "bad"]:
        with pytest.raises(ValueError):
            index.search_spectrum(precursor_mz=100.0, ppm_tolerances=(value,))  # type: ignore[arg-type]


def test_search_rejects_query_values_outside_float32_without_warning(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    index = make_index()
    monkeypatch.setattr(
        retrieval_module,
        "spectrum_to_feature_vector",
        lambda *args, **kwargs: np.array([1.0, 1e100], dtype=np.float64),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        with pytest.raises(ValueError, match="faixa representável em float32"):
            index.search_spectrum(precursor_mz=None)


def test_search_uses_cosine_similarity_without_mass(monkeypatch: pytest.MonkeyPatch) -> None:
    index = RetrievalIndex(
        np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32),
        make_metadata(["A", "B"], smiles=["CC", "CO"]),
    )
    patch_query_vector(monkeypatch)
    result = index.search_spectrum(precursor_mz=None, top_k=2)
    assert [item["inchikey14"] for item in result] == ["A", "B"]
    assert result[0]["cosine_score"] == pytest.approx(1.0)
    assert result[0]["score"] == pytest.approx(1.0)


def test_search_does_not_assign_mass_score_without_mass(monkeypatch: pytest.MonkeyPatch) -> None:
    index = make_index(metadata=make_metadata(["A"], smiles=["CC"]))
    patch_query_vector(monkeypatch)
    result = index.search_spectrum(precursor_mz=None, top_k=1)
    assert len(result) == 1
    assert result[0]["mass_score"] == 0.0
    assert result[0]["mass_error_ppm"] is None


def test_search_mass_filter_never_falls_back_outside_ppm(monkeypatch: pytest.MonkeyPatch) -> None:
    index = RetrievalIndex(
        np.array([[1.0, 0.0], [0.9, 0.1]], dtype=np.float32),
        pd.DataFrame(
            {
                "inchikey14": ["NEAR", "FAR"],
                "normalized_smiles": ["CC", "CO"],
                "exact_mass": [100.0001, 101.0],
            }
        ),
    )
    patch_query_vector(monkeypatch)
    result = index.search_spectrum(
        precursor_mz=101.007276,
        adduct="[M+H]+",
        ppm_tolerances=(1.0, 5.0),
        top_k=10,
    )
    assert [item["inchikey14"] for item in result] == ["NEAR"]


def test_search_returns_empty_when_no_mass_candidate_is_in_window(monkeypatch: pytest.MonkeyPatch) -> None:
    index = RetrievalIndex(
        np.array([[1.0, 0.0]], dtype=np.float32),
        pd.DataFrame({"inchikey14": ["FAR"], "normalized_smiles": ["CC"], "exact_mass": [150.0]}),
    )
    patch_query_vector(monkeypatch)
    result = index.search_spectrum(
        precursor_mz=101.007276,
        adduct="[M+H]+",
        ppm_tolerances=(5.0,),
        top_k=5,
    )
    assert result == []


def test_search_uses_largest_window_when_smaller_windows_have_too_few_hits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    index = RetrievalIndex(
        np.eye(2, dtype=np.float32),
        pd.DataFrame(
            {
                "inchikey14": ["A", "B"],
                "normalized_smiles": ["CC", "CO"],
                "exact_mass": [100.0, 100.0005],
            }
        ),
    )
    patch_query_vector(monkeypatch)
    result = index.search_spectrum(
        precursor_mz=101.007276,
        adduct="[M+H]+",
        ppm_tolerances=(1.0, 10.0),
        top_k=5,
    )
    assert {item["inchikey14"] for item in result} == {"A", "B"}


def test_search_consolidates_duplicate_keys_and_excludes_target(monkeypatch: pytest.MonkeyPatch) -> None:
    vectors = np.array([[1.0, 0.0], [0.8, 0.6], [0.0, 1.0]], dtype=np.float32)
    metadata = pd.DataFrame(
        {
            "inchikey14": ["KEY_A", "KEY_A", "KEY_B"],
            "normalized_smiles": ["CCO", "CCO", "CCN"],
            "exact_mass": [100.0, 100.0, 100.0],
        }
    )
    index = RetrievalIndex(vectors, metadata)
    patch_query_vector(monkeypatch)
    all_hits = index.search_spectrum(precursor_mz=101.007276, adduct="[M+H]+", top_k=5)
    assert [hit["inchikey14"] for hit in all_hits] == ["KEY_A", "KEY_B"]
    assert all_hits[0]["support_count"] == 2
    assert all_hits[0]["candidate_rank"] == 1
    filtered = index.search_spectrum(
        precursor_mz=101.007276,
        adduct="[M+H]+",
        top_k=5,
        exclude_inchikey14="KEY_A",
    )
    assert [hit["inchikey14"] for hit in filtered] == ["KEY_B"]


def test_search_prefers_valid_smiles_occurrence(monkeypatch: pytest.MonkeyPatch) -> None:
    index = RetrievalIndex(
        np.array([[1.0, 0.0], [0.8, 0.6]], dtype=np.float32),
        pd.DataFrame(
            {
                "inchikey14": ["A", "A"],
                "normalized_smiles": [None, "CCO"],
                "exact_mass": [100.0, 100.0],
            }
        ),
    )
    patch_query_vector(monkeypatch)
    result = index.search_spectrum(precursor_mz=101.007276, adduct="[M+H]+", top_k=5)
    assert len(result) == 1
    assert result[0]["smiles"] == "CCO"
    assert result[0]["support_count"] == 1


def test_save_and_load_roundtrip(tmp_path: Path) -> None:
    vectors = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    metadata = make_metadata(["MOL1", "MOL2"], masses=[150.0, 250.0], smiles=["CCO", "CCN"])
    index = RetrievalIndex(vectors, metadata)
    base = tmp_path / "idx_store"
    index.save(base)
    loaded = RetrievalIndex.load(base)
    np.testing.assert_allclose(loaded.vectors, index.vectors)
    assert loaded.metadata["inchikey14"].tolist() == ["MOL1", "MOL2"]


def test_load_rejects_missing_files(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        RetrievalIndex.load(tmp_path / "missing")


def test_load_validates_float32_range_before_cast(tmp_path: Path) -> None:
    base = tmp_path / "bad_index"
    np.savez_compressed(f"{base}.npz", vectors=np.array([[1e100]], dtype=np.float64))
    pd.DataFrame({"inchikey14": ["A"]}).to_parquet(f"{base}.parquet", index=False)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        with pytest.raises(ValueError, match="faixa representável em float32"):
            RetrievalIndex.load(base)


def test_build_from_train_parquet_and_close(tmp_path: Path) -> None:
    parquet_path = tmp_path / "train_sample.parquet"
    table = pa.table(
        {
            "inchikey14": ["AAAAAAAAAAAAAA", "BBBBBBBBBBBBBB"],
            "normalized_smiles": ["CCO", "CCN"],
            "exact_mass": [46.041865, 45.057849],
            "precursor_mz": [47.049141, 46.065125],
            "adduct": ["[M+H]+", "[M+H]+"],
            "ionization_mode": ["positive", "positive"],
            "ms2_mzs": [[47.05, 29.04], [46.07, 30.03]],
            "ms2_normalized_intensities": [[1.0, 0.5], [1.0, 0.6]],
        }
    )
    pq.write_table(table, parquet_path, row_group_size=1)
    index = RetrievalIndex.build_from_train_parquet(parquet_path, batch_size=1)
    assert index.vectors.shape[0] == 2
    assert len(index.metadata) == 2
    temp_dir = index._temporary_storage
    assert temp_dir is not None and Path(temp_dir.name).exists()
    index.close()
    assert index._temporary_storage is None
    assert not Path(temp_dir.name).exists()
    with pytest.raises(RuntimeError):
        index.search_spectrum(precursor_mz=None)


def test_build_from_train_parquet_rejects_missing_required_column(tmp_path: Path) -> None:
    parquet_path = tmp_path / "bad.parquet"
    pq.write_table(pa.table({"precursor_mz": [100.0]}), parquet_path)
    with pytest.raises(ValueError, match="Colunas obrigatórias ausentes"):
        RetrievalIndex.build_from_train_parquet(parquet_path)


def test_build_from_train_parquet_rejects_invalid_batch_size(tmp_path: Path) -> None:
    parquet_path = tmp_path / "train.parquet"
    pq.write_table(
        pa.table(
            {
                "ms2_mzs": [[1.0]],
                "ms2_normalized_intensities": [[1.0]],
                "precursor_mz": [100.0],
            }
        ),
        parquet_path,
    )
    for value in [0, -1, True, 1.5]:
        with pytest.raises(ValueError):
            RetrievalIndex.build_from_train_parquet(parquet_path, batch_size=value)  # type: ignore[arg-type]


def test_build_from_train_parquet_handles_multiple_row_groups(tmp_path: Path) -> None:
    parquet_path = tmp_path / "multi_group.parquet"
    table = pa.table(
        {
            "inchikey14": ["A", "B", "C"],
            "normalized_smiles": ["CC", "CO", "CN"],
            "precursor_mz": [31.0, 33.0, 35.0],
            "ms2_mzs": [[10.0], [11.0], [12.0]],
            "ms2_normalized_intensities": [[1.0], [1.0], [1.0]],
        }
    )
    pq.write_table(table, parquet_path, row_group_size=1)
    index = RetrievalIndex.build_from_train_parquet(parquet_path, batch_size=2)
    try:
        assert index.vectors.shape[0] == 3
        assert index.metadata["inchikey14"].tolist() == ["A", "B", "C"]
    finally:
        index.close()


def test_build_from_train_parquet_rejects_non_finite_or_out_of_range_feature(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    parquet_path = tmp_path / "feature_values.parquet"
    pq.write_table(
        pa.table(
            {
                "precursor_mz": [100.0],
                "ms2_mzs": [[10.0]],
                "ms2_normalized_intensities": [[1.0]],
            }
        ),
        parquet_path,
    )
    monkeypatch.setattr(
        retrieval_module,
        "spectrum_to_feature_vector",
        lambda *args, **kwargs: np.array([1.0, 1e100], dtype=np.float64),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        with pytest.raises(ValueError, match="faixa representável em float32"):
            RetrievalIndex.build_from_train_parquet(parquet_path, batch_size=1)


def test_close_is_idempotent() -> None:
    index = make_index()
    index.close()
    index.close()
    assert index._closed is True


def test_context_manager_closes_index() -> None:
    index = make_index()
    with index as opened:
        assert opened is index
        assert not opened._closed
    assert index._closed
    with pytest.raises(RuntimeError):
        index.search_spectrum(precursor_mz=None)