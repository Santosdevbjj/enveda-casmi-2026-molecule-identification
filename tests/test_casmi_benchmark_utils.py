from __future__ import annotations

import pandas as pd
import pytest

from casmi.benchmark_utils import (
    benchmark_sample_by_molecule,
    benchmark_sample_by_spectra,
    describe_sample,
    print_sample_summary,
    sample_by_molecule,
    sample_by_spectra,
)


@pytest.fixture
def toy_df() -> pd.DataFrame:

    rows = []

    for molecule in range(10):

        for spectrum in range(3):

            rows.append(
                {
                    "inchikey14": f"MOL{molecule:011d}",
                    "spectrum_id": spectrum,
                    "value": molecule * 10 + spectrum,
                }
            )

    return pd.DataFrame(rows)


# ==========================================================
# sample_by_molecule
# ==========================================================


def test_sample_by_molecule_preserves_complete_molecules(
    toy_df: pd.DataFrame,
) -> None:

    sampled = sample_by_molecule(
        toy_df,
        max_molecules=4,
        random_state=42,
    )

    counts = (
        sampled.groupby("inchikey14")
        .size()
        .tolist()
    )

    assert len(sampled["inchikey14"].unique()) == 4
    assert set(counts) == {3}


def test_sample_by_molecule_is_reproducible(
    toy_df: pd.DataFrame,
) -> None:

    a = sample_by_molecule(
        toy_df,
        max_molecules=5,
        random_state=42,
    )

    b = sample_by_molecule(
        toy_df,
        max_molecules=5,
        random_state=42,
    )

    pd.testing.assert_frame_equal(a, b)


def test_sample_by_molecule_returns_full_dataset_when_small(
    toy_df: pd.DataFrame,
) -> None:

    sampled = sample_by_molecule(
        toy_df,
        max_molecules=100,
    )

    assert len(sampled) == len(toy_df)


def test_sample_by_molecule_custom_column() -> None:

    df = pd.DataFrame(
        {
            "custom_mol_col": ["m1", "m1", "m2", "m3"],
            "value": [1, 2, 3, 4],
        }
    )

    sampled = sample_by_molecule(
        df,
        max_molecules=2,
        molecule_column="custom_mol_col",
        random_state=42,
    )

    assert sampled["custom_mol_col"].nunique() == 2


@pytest.mark.parametrize(
    "value",
    [0, -1, True, False, 2.5, "5"],
)
def test_sample_by_molecule_rejects_invalid_max_molecules(
    toy_df: pd.DataFrame,
    value,
) -> None:

    with pytest.raises(ValueError):
        sample_by_molecule(
            toy_df,
            max_molecules=value,
        )


def test_sample_by_molecule_requires_dataframe() -> None:

    with pytest.raises(TypeError):
        sample_by_molecule(
            [],
            max_molecules=2,
        )


def test_sample_by_molecule_requires_column(
    toy_df: pd.DataFrame,
) -> None:

    with pytest.raises(ValueError):
        sample_by_molecule(
            toy_df,
            max_molecules=2,
            molecule_column="missing",
        )


# ==========================================================
# sample_by_spectra
# ==========================================================


def test_sample_by_spectra_reduces_size(
    toy_df: pd.DataFrame,
) -> None:

    sampled = sample_by_spectra(
        toy_df,
        max_spectra=8,
        random_state=42,
    )

    assert len(sampled) == 8


def test_sample_by_spectra_is_reproducible(
    toy_df: pd.DataFrame,
) -> None:

    a = sample_by_spectra(
        toy_df,
        max_spectra=7,
        random_state=42,
    )

    b = sample_by_spectra(
        toy_df,
        max_spectra=7,
        random_state=42,
    )

    pd.testing.assert_frame_equal(a, b)


def test_sample_by_spectra_returns_full_dataset_when_small(
    toy_df: pd.DataFrame,
) -> None:

    sampled = sample_by_spectra(
        toy_df,
        max_spectra=100,
    )

    assert len(sampled) == len(toy_df)


@pytest.mark.parametrize(
    "value",
    [0, -1, True, False, 12.3, "100"],
)
def test_sample_by_spectra_rejects_invalid_max_spectra(
    toy_df: pd.DataFrame,
    value,
) -> None:

    with pytest.raises(ValueError):
        sample_by_spectra(
            toy_df,
            max_spectra=value,
        )


def test_sample_by_spectra_requires_dataframe() -> None:

    with pytest.raises(TypeError):
        sample_by_spectra(
            [],
            max_spectra=10,
        )


# ==========================================================
# describe_sample
# ==========================================================


def test_describe_sample_counts_rows_and_molecules(
    toy_df: pd.DataFrame,
) -> None:

    result = describe_sample(toy_df)

    assert result == {
        "rows": 30,
        "molecules": 10,
    }


def test_describe_sample_without_molecule_column() -> None:

    df = pd.DataFrame(
        {
            "x": [1, 2, 3],
        }
    )

    result = describe_sample(df)

    assert result == {
        "rows": 3,
    }


def test_describe_sample_requires_dataframe() -> None:

    with pytest.raises(TypeError):
        describe_sample([])


# ==========================================================
# print_sample_summary
# ==========================================================


def test_print_sample_summary_outputs_text(
    toy_df: pd.DataFrame,
    capsys: pytest.CaptureFixture[str],
) -> None:

    print_sample_summary(
        toy_df,
        title="Benchmark",
    )

    captured = capsys.readouterr()

    assert "Benchmark" in captured.out
    assert "Espectros" in captured.out
    assert "Moléculas" in captured.out


# ==========================================================
# benchmark wrappers
# ==========================================================


def test_benchmark_sample_by_molecule_returns_dataframe(
    toy_df: pd.DataFrame,
) -> None:

    sampled = benchmark_sample_by_molecule(
        toy_df,
        max_molecules=3,
    )

    assert isinstance(
        sampled,
        pd.DataFrame,
    )

    assert (
        sampled["inchikey14"]
        .nunique()
        <= 3
    )


def test_benchmark_sample_by_spectra_returns_dataframe(
    toy_df: pd.DataFrame,
) -> None:

    sampled = benchmark_sample_by_spectra(
        toy_df,
        max_spectra=5,
    )

    assert isinstance(
        sampled,
        pd.DataFrame,
    )

    assert len(sampled) == 5