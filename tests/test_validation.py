from __future__ import annotations

from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from casmi.validation import (
    molecular_holdout,
    molecular_holdout_parquet,
)


# ---------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------


@pytest.fixture
def sample_spectra() -> pd.DataFrame:
    """100 identidades, cada uma com três espectros (300 linhas)."""
    records = []

    for molecule_number in range(100):
        molecular_key = f"MOL_{molecule_number:04d}"

        for spectrum_number in range(3):
            records.append(
                {
                    "inchikey14": molecular_key,
                    "spectrum_id": (
                        f"SPEC_{molecule_number:04d}_{spectrum_number}"
                    ),
                    "precursor_mz": 100.0 + molecule_number,
                    "intensity": 50.0 + spectrum_number,
                }
            )

    return pd.DataFrame(records)


@pytest.fixture
def sample_parquet(tmp_path: Path) -> tuple[Path, pd.DataFrame]:
    """
    Parquet com 50 identidades e número variável de espectros por identidade.
    """
    records = []

    for molecule_number in range(50):
        molecular_key = f"MOL_{molecule_number:04d}"
        spectrum_count = 1 + (molecule_number % 3)

        for spectrum_number in range(spectrum_count):
            records.append(
                {
                    "inchikey14": molecular_key,
                    "spectrum_id": (
                        f"SPEC_{molecule_number:04d}_{spectrum_number}"
                    ),
                    "precursor_mz": 100.0 + molecule_number,
                    "intensity": 50.0 + spectrum_number,
                }
            )

    df = pd.DataFrame(records)
    path = tmp_path / "synthetic_train.parquet"
    df.to_parquet(path, index=False)

    return path, df


def _write_parquet(
    path: Path,
    df: pd.DataFrame,
    *,
    schema: pa.Schema | None = None,
) -> Path:
    """Write a small test Parquet, optionally with an explicit Arrow schema."""
    table = pa.Table.from_pandas(df, schema=schema, preserve_index=False)
    pq.write_table(table, path)
    return path


# ---------------------------------------------------------------------
# DataFrame split: correctness and preservation
# ---------------------------------------------------------------------


def test_molecular_holdout_returns_two_non_empty_dataframes(
    sample_spectra: pd.DataFrame,
) -> None:
    train, valid = molecular_holdout(sample_spectra)

    assert isinstance(train, pd.DataFrame)
    assert isinstance(valid, pd.DataFrame)
    assert not train.empty
    assert not valid.empty


def test_molecular_holdout_preserves_all_records(
    sample_spectra: pd.DataFrame,
) -> None:
    train, valid = molecular_holdout(sample_spectra)

    assert len(train) + len(valid) == len(sample_spectra)


def test_molecular_holdout_has_no_identity_overlap(
    sample_spectra: pd.DataFrame,
) -> None:
    train, valid = molecular_holdout(sample_spectra)

    assert set(train["inchikey14"]).isdisjoint(set(valid["inchikey14"]))


def test_molecular_holdout_keeps_all_spectra_of_each_identity_together(
    sample_spectra: pd.DataFrame,
) -> None:
    train, valid = molecular_holdout(sample_spectra)

    train_keys = set(train["inchikey14"])
    valid_keys = set(valid["inchikey14"])

    assert train_keys.isdisjoint(valid_keys)

    for molecular_key, original_group in sample_spectra.groupby("inchikey14"):
        if molecular_key in train_keys:
            resulting_group = train.loc[
                train["inchikey14"] == molecular_key
            ]
        else:
            resulting_group = valid.loc[
                valid["inchikey14"] == molecular_key
            ]

        pd.testing.assert_frame_equal(
            resulting_group.reset_index(drop=True),
            original_group.reset_index(drop=True),
        )


def test_molecular_holdout_preserves_original_indices(
    sample_spectra: pd.DataFrame,
) -> None:
    train, valid = molecular_holdout(sample_spectra)

    resulting_indices = train.index.tolist() + valid.index.tolist()

    assert sorted(resulting_indices) == sorted(sample_spectra.index.tolist())


def test_molecular_holdout_preserves_columns_and_values(
    sample_spectra: pd.DataFrame,
) -> None:
    train, valid = molecular_holdout(sample_spectra)

    assert train.columns.tolist() == sample_spectra.columns.tolist()
    assert valid.columns.tolist() == sample_spectra.columns.tolist()

    combined = pd.concat([train, valid]).sort_index()
    pd.testing.assert_frame_equal(combined, sample_spectra)


def test_molecular_holdout_supports_non_unique_dataframe_index(
    sample_spectra: pd.DataFrame,
) -> None:
    df = sample_spectra.copy()
    df.index = [index // 2 for index in range(len(df))]

    train, valid = molecular_holdout(df)

    assert len(train) + len(valid) == len(df)
    assert set(train["inchikey14"]).isdisjoint(set(valid["inchikey14"]))


# ---------------------------------------------------------------------
# DataFrame split: proportion, determinism, and custom group column
# ---------------------------------------------------------------------


def test_molecular_holdout_uses_expected_group_proportion(
    sample_spectra: pd.DataFrame,
) -> None:
    _, valid = molecular_holdout(
        sample_spectra,
        test_size=0.15,
        random_state=42,
    )

    assert valid["inchikey14"].nunique() == 15


def test_molecular_holdout_is_reproducible(
    sample_spectra: pd.DataFrame,
) -> None:
    train_1, valid_1 = molecular_holdout(sample_spectra, random_state=42)
    train_2, valid_2 = molecular_holdout(sample_spectra, random_state=42)

    assert train_1.index.tolist() == train_2.index.tolist()
    assert valid_1.index.tolist() == valid_2.index.tolist()


def test_molecular_holdout_changes_with_random_state(
    sample_spectra: pd.DataFrame,
) -> None:
    _, valid_1 = molecular_holdout(sample_spectra, random_state=42)
    _, valid_2 = molecular_holdout(sample_spectra, random_state=123)

    assert set(valid_1["inchikey14"]) != set(valid_2["inchikey14"])


def test_molecular_holdout_supports_custom_group_column(
    sample_spectra: pd.DataFrame,
) -> None:
    df = sample_spectra.rename(
        columns={"inchikey14": "molecular_identity"}
    )

    train, valid = molecular_holdout(
        df,
        group_col="molecular_identity",
    )

    assert set(train["molecular_identity"]).isdisjoint(
        set(valid["molecular_identity"])
    )


# ---------------------------------------------------------------------
# DataFrame split: invalid inputs
# ---------------------------------------------------------------------


def test_molecular_holdout_rejects_non_dataframe() -> None:
    with pytest.raises(TypeError, match="pandas DataFrame"):
        molecular_holdout([])  # type: ignore[arg-type]


def test_molecular_holdout_rejects_empty_dataframe() -> None:
    df = pd.DataFrame(columns=["inchikey14"])

    with pytest.raises(ValueError, match="não pode estar vazio"):
        molecular_holdout(df)


def test_molecular_holdout_rejects_missing_group_column(
    sample_spectra: pd.DataFrame,
) -> None:
    with pytest.raises(KeyError, match="Coluna de agrupamento ausente"):
        molecular_holdout(sample_spectra, group_col="missing_column")


@pytest.mark.parametrize("invalid_name", ["", " ", "\t", None, 123])
def test_molecular_holdout_rejects_invalid_group_column_name(
    sample_spectra: pd.DataFrame,
    invalid_name: object,
) -> None:
    with pytest.raises(ValueError, match="string não vazia"):
        molecular_holdout(
            sample_spectra,
            group_col=invalid_name,  # type: ignore[arg-type]
        )


def test_molecular_holdout_rejects_missing_identities(
    sample_spectra: pd.DataFrame,
) -> None:
    df = sample_spectra.copy()
    df.loc[0, "inchikey14"] = None

    with pytest.raises(ValueError, match="identidades ausentes"):
        molecular_holdout(df)


def test_molecular_holdout_rejects_empty_identities(
    sample_spectra: pd.DataFrame,
) -> None:
    df = sample_spectra.copy()
    df.loc[0, "inchikey14"] = "   "

    with pytest.raises(ValueError, match="identidades vazias"):
        molecular_holdout(df)


def test_molecular_holdout_rejects_non_string_identities(
    sample_spectra: pd.DataFrame,
) -> None:
    df = sample_spectra.copy()
    df["inchikey14"] = df["inchikey14"].astype(object)
    df.loc[0, "inchikey14"] = 12345

    with pytest.raises(TypeError, match="identidades textuais"):
        molecular_holdout(df)


def test_molecular_holdout_rejects_single_identity() -> None:
    df = pd.DataFrame(
        {
            "inchikey14": ["SAME", "SAME", "SAME"],
            "spectrum_id": ["S1", "S2", "S3"],
        }
    )

    with pytest.raises(ValueError, match="pelo menos duas identidades"):
        molecular_holdout(df)


@pytest.mark.parametrize(
    "invalid_test_size",
    [
        0,
        1,
        -0.1,
        1.1,
        -1,
        2,
        float("nan"),
        float("inf"),
        float("-inf"),
        True,
        False,
        "0.15",
        None,
    ],
)
def test_molecular_holdout_rejects_invalid_test_size(
    sample_spectra: pd.DataFrame,
    invalid_test_size: object,
) -> None:
    with pytest.raises(ValueError, match="entre 0 e 1"):
        molecular_holdout(
            sample_spectra,
            test_size=invalid_test_size,  # type: ignore[arg-type]
        )


@pytest.mark.parametrize(
    "invalid_random_state",
    [True, False, 42.0, "42", None],
)
def test_molecular_holdout_rejects_non_integer_random_state(
    sample_spectra: pd.DataFrame,
    invalid_random_state: object,
) -> None:
    with pytest.raises(TypeError, match="número inteiro"):
        molecular_holdout(
            sample_spectra,
            random_state=invalid_random_state,  # type: ignore[arg-type]
        )


@pytest.mark.parametrize("invalid_random_state", [-1, 2**32])
def test_molecular_holdout_rejects_out_of_range_random_state(
    sample_spectra: pd.DataFrame,
    invalid_random_state: int,
) -> None:
    with pytest.raises(ValueError, match=r"0 e 2\*\*32 - 1"):
        molecular_holdout(
            sample_spectra,
            random_state=invalid_random_state,
        )


# ---------------------------------------------------------------------
# Parquet split: successful operation and data integrity
# ---------------------------------------------------------------------


def test_molecular_holdout_parquet_creates_two_files(
    sample_parquet: tuple[Path, pd.DataFrame],
    tmp_path: Path,
) -> None:
    source_path, _ = sample_parquet
    train_path = tmp_path / "train.parquet"
    valid_path = tmp_path / "valid.parquet"

    result = molecular_holdout_parquet(
        input_path=source_path,
        train_output_path=train_path,
        valid_output_path=valid_path,
        test_size=0.20,
        random_state=42,
        batch_size=7,
    )

    assert train_path.is_file()
    assert valid_path.is_file()
    assert result["train_path"] == str(train_path.resolve())
    assert result["valid_path"] == str(valid_path.resolve())


def test_molecular_holdout_parquet_preserves_all_rows_and_schema(
    sample_parquet: tuple[Path, pd.DataFrame],
    tmp_path: Path,
) -> None:
    source_path, original_df = sample_parquet
    train_path = tmp_path / "train.parquet"
    valid_path = tmp_path / "valid.parquet"

    result = molecular_holdout_parquet(
        input_path=source_path,
        train_output_path=train_path,
        valid_output_path=valid_path,
        test_size=0.20,
        random_state=42,
        batch_size=7,
    )

    train_df = pq.read_table(train_path).to_pandas()
    valid_df = pq.read_table(valid_path).to_pandas()

    assert result["total_rows"] == len(original_df)
    assert result["train_rows"] == len(train_df)
    assert result["valid_rows"] == len(valid_df)
    assert len(train_df) + len(valid_df) == len(original_df)
    assert result["identity_overlap"] == 0

    assert set(train_df["inchikey14"]).isdisjoint(
        set(valid_df["inchikey14"])
    )
    assert (
        train_df["inchikey14"].nunique()
        == result["train_molecular_identities"]
    )
    assert (
        valid_df["inchikey14"].nunique()
        == result["valid_molecular_identities"]
    )
    assert (
        result["train_molecular_identities"]
        + result["valid_molecular_identities"]
        == result["total_molecular_identities"]
    )

    assert pq.read_schema(train_path).equals(pq.read_schema(source_path))
    assert pq.read_schema(valid_path).equals(pq.read_schema(source_path))

    combined = pd.concat([train_df, valid_df], ignore_index=True)
    original_sorted = original_df.sort_values(
        ["inchikey14", "spectrum_id"]
    ).reset_index(drop=True)
    combined_sorted = combined.sort_values(
        ["inchikey14", "spectrum_id"]
    ).reset_index(drop=True)
    pd.testing.assert_frame_equal(combined_sorted, original_sorted)


def test_molecular_holdout_parquet_preserves_arrow_schema_metadata(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source_metadata.parquet"
    train_path = tmp_path / "train_metadata.parquet"
    valid_path = tmp_path / "valid_metadata.parquet"

    schema = pa.schema(
        [
            pa.field("inchikey14", pa.string()),
            pa.field("spectrum_id", pa.string()),
            pa.field("signal", pa.float64()),
        ],
        metadata={b"dataset": b"validation-test"},
    )
    table = pa.Table.from_pydict(
        {
            "inchikey14": ["A", "A", "B", "B", "C", "C"],
            "spectrum_id": ["S1", "S2", "S3", "S4", "S5", "S6"],
            "signal": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        },
        schema=schema,
    )
    pq.write_table(table, source)

    molecular_holdout_parquet(
        source,
        train_path,
        valid_path,
        test_size=0.34,
        random_state=7,
        batch_size=2,
    )

    assert pq.read_schema(train_path).equals(
        pq.read_schema(source),
        check_metadata=True,
    )
    assert pq.read_schema(valid_path).equals(
        pq.read_schema(source),
        check_metadata=True,
    )


def test_molecular_holdout_parquet_supports_nested_output_directories(
    sample_parquet: tuple[Path, pd.DataFrame],
    tmp_path: Path,
) -> None:
    source_path, _ = sample_parquet
    train_path = tmp_path / "nested" / "train.parquet"
    valid_path = tmp_path / "other_nested" / "valid.parquet"

    molecular_holdout_parquet(
        source_path,
        train_path,
        valid_path,
        test_size=0.20,
        random_state=42,
        batch_size=9,
    )

    assert train_path.is_file()
    assert valid_path.is_file()


# ---------------------------------------------------------------------
# Parquet split: overwrite and path validation
# ---------------------------------------------------------------------


def test_molecular_holdout_parquet_rejects_existing_outputs_without_overwrite(
    sample_parquet: tuple[Path, pd.DataFrame],
    tmp_path: Path,
) -> None:
    source_path, _ = sample_parquet
    train_path = tmp_path / "train.parquet"
    valid_path = tmp_path / "valid.parquet"

    molecular_holdout_parquet(
        source_path,
        train_path,
        valid_path,
        test_size=0.20,
        random_state=42,
    )

    original_train_bytes = train_path.read_bytes()
    original_valid_bytes = valid_path.read_bytes()

    with pytest.raises(FileExistsError):
        molecular_holdout_parquet(
            source_path,
            train_path,
            valid_path,
            test_size=0.25,
            random_state=99,
            overwrite=False,
        )

    assert train_path.read_bytes() == original_train_bytes
    assert valid_path.read_bytes() == original_valid_bytes


def test_molecular_holdout_parquet_overwrites_existing_outputs(
    sample_parquet: tuple[Path, pd.DataFrame],
    tmp_path: Path,
) -> None:
    source_path, _ = sample_parquet
    train_path = tmp_path / "train.parquet"
    valid_path = tmp_path / "valid.parquet"

    molecular_holdout_parquet(
        source_path,
        train_path,
        valid_path,
        test_size=0.20,
        random_state=42,
    )

    result = molecular_holdout_parquet(
        source_path,
        train_path,
        valid_path,
        test_size=0.25,
        random_state=99,
        overwrite=True,
    )

    assert result["random_state"] == 99
    assert train_path.is_file()
    assert valid_path.is_file()
    assert not list(tmp_path.glob("*.backup.parquet"))


def test_molecular_holdout_parquet_rejects_same_output_path(
    sample_parquet: tuple[Path, pd.DataFrame],
    tmp_path: Path,
) -> None:
    source_path, _ = sample_parquet
    output_path = tmp_path / "same.parquet"

    with pytest.raises(ValueError, match="precisam ser diferentes"):
        molecular_holdout_parquet(
            source_path,
            output_path,
            output_path,
        )


def test_molecular_holdout_parquet_rejects_source_as_output(
    sample_parquet: tuple[Path, pd.DataFrame],
    tmp_path: Path,
) -> None:
    source_path, _ = sample_parquet
    valid_path = tmp_path / "valid.parquet"

    with pytest.raises(ValueError, match="não podem sobrescrever"):
        molecular_holdout_parquet(
            source_path,
            source_path,
            valid_path,
        )


@pytest.mark.parametrize(
    ("train_name", "valid_name", "message"),
    [
        ("train.csv", "valid.parquet", "train_output_path"),
        ("train.parquet", "valid.csv", "valid_output_path"),
    ],
)
def test_molecular_holdout_parquet_rejects_non_parquet_output_names(
    sample_parquet: tuple[Path, pd.DataFrame],
    tmp_path: Path,
    train_name: str,
    valid_name: str,
    message: str,
) -> None:
    source_path, _ = sample_parquet

    with pytest.raises(ValueError, match=message):
        molecular_holdout_parquet(
            source_path,
            tmp_path / train_name,
            tmp_path / valid_name,
        )


def test_molecular_holdout_parquet_rejects_output_directory(
    sample_parquet: tuple[Path, pd.DataFrame],
    tmp_path: Path,
) -> None:
    source_path, _ = sample_parquet
    train_path = tmp_path / "train.parquet"
    valid_path = tmp_path / "valid.parquet"
    train_path.mkdir()

    with pytest.raises(ValueError, match="não é um arquivo regular"):
        molecular_holdout_parquet(
            source_path,
            train_path,
            valid_path,
            overwrite=True,
        )


# ---------------------------------------------------------------------
# Parquet split: invalid source data and parameters
# ---------------------------------------------------------------------


def test_molecular_holdout_parquet_rejects_missing_group_column(
    sample_parquet: tuple[Path, pd.DataFrame],
    tmp_path: Path,
) -> None:
    source_path, _ = sample_parquet

    with pytest.raises(KeyError, match="Coluna de agrupamento ausente"):
        molecular_holdout_parquet(
            source_path,
            tmp_path / "train.parquet",
            tmp_path / "valid.parquet",
            group_col="not_present",
        )


def test_molecular_holdout_parquet_rejects_non_string_group_type(
    tmp_path: Path,
) -> None:
    source_path = tmp_path / "numeric_identity.parquet"
    _write_parquet(
        source_path,
        pd.DataFrame(
            {
                "inchikey14": [1, 1, 2, 2],
                "spectrum_id": ["S1", "S2", "S3", "S4"],
            }
        ),
    )

    with pytest.raises(TypeError, match="tipo textual"):
        molecular_holdout_parquet(
            source_path,
            tmp_path / "train.parquet",
            tmp_path / "valid.parquet",
        )


def test_molecular_holdout_parquet_rejects_null_identities(
    tmp_path: Path,
) -> None:
    source_path = tmp_path / "null_identity.parquet"
    _write_parquet(
        source_path,
        pd.DataFrame(
            {
                "inchikey14": ["A", None, "B"],
                "spectrum_id": ["S1", "S2", "S3"],
            }
        ),
    )

    with pytest.raises(ValueError, match="identidades ausentes"):
        molecular_holdout_parquet(
            source_path,
            tmp_path / "train.parquet",
            tmp_path / "valid.parquet",
        )


def test_molecular_holdout_parquet_rejects_blank_identities(
    tmp_path: Path,
) -> None:
    source_path = tmp_path / "blank_identity.parquet"
    _write_parquet(
        source_path,
        pd.DataFrame(
            {
                "inchikey14": ["A", "   ", "B"],
                "spectrum_id": ["S1", "S2", "S3"],
            }
        ),
    )

    with pytest.raises(ValueError, match="identidades vazias"):
        molecular_holdout_parquet(
            source_path,
            tmp_path / "train.parquet",
            tmp_path / "valid.parquet",
        )


def test_molecular_holdout_parquet_rejects_only_one_identity(
    tmp_path: Path,
) -> None:
    source_path = tmp_path / "one_identity.parquet"
    _write_parquet(
        source_path,
        pd.DataFrame(
            {
                "inchikey14": ["A", "A", "A"],
                "spectrum_id": ["S1", "S2", "S3"],
            }
        ),
    )

    with pytest.raises(ValueError, match="pelo menos duas identidades"):
        molecular_holdout_parquet(
            source_path,
            tmp_path / "train.parquet",
            tmp_path / "valid.parquet",
        )


@pytest.mark.parametrize(
    "invalid_batch_size",
    [0, -1, 1.5, True, "100", None],
)
def test_molecular_holdout_parquet_rejects_invalid_batch_size(
    sample_parquet: tuple[Path, pd.DataFrame],
    tmp_path: Path,
    invalid_batch_size: object,
) -> None:
    source_path, _ = sample_parquet

    expected_exception = TypeError if (
        isinstance(invalid_batch_size, (bool, float, str))
        or invalid_batch_size is None
    ) else ValueError

    with pytest.raises(expected_exception):
        molecular_holdout_parquet(
            source_path,
            tmp_path / "train.parquet",
            tmp_path / "valid.parquet",
            batch_size=invalid_batch_size,  # type: ignore[arg-type]
        )


@pytest.mark.parametrize(
    "invalid_overwrite",
    [0, 1, "true", None],
)
def test_molecular_holdout_parquet_rejects_non_boolean_overwrite(
    sample_parquet: tuple[Path, pd.DataFrame],
    tmp_path: Path,
    invalid_overwrite: object,
) -> None:
    source_path, _ = sample_parquet

    with pytest.raises(TypeError, match="valor booleano"):
        molecular_holdout_parquet(
            source_path,
            tmp_path / "train.parquet",
            tmp_path / "valid.parquet",
            overwrite=invalid_overwrite,  # type: ignore[arg-type]
        )


# ---------------------------------------------------------------------
# Parquet split: failure safety
# ---------------------------------------------------------------------


def test_molecular_holdout_parquet_does_not_leave_partial_outputs_on_bad_source(
    tmp_path: Path,
) -> None:
    source_path = tmp_path / "bad_source.parquet"
    _write_parquet(
        source_path,
        pd.DataFrame(
            {
                "inchikey14": ["A", "B", None, "C"],
                "spectrum_id": ["S1", "S2", "S3", "S4"],
            }
        ),
    )

    train_path = tmp_path / "train.parquet"
    valid_path = tmp_path / "valid.parquet"

    with pytest.raises(ValueError, match="identidades ausentes"):
        molecular_holdout_parquet(
            source_path,
            train_path,
            valid_path,
            batch_size=2,
        )

    assert not train_path.exists()
    assert not valid_path.exists()
    assert not list(tmp_path.glob("*.tmp.parquet"))


def test_molecular_holdout_parquet_preserves_previous_outputs_if_split_fails(
    sample_parquet: tuple[Path, pd.DataFrame],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import casmi.validation as validation_module

    source_path, _ = sample_parquet
    train_path = tmp_path / "train.parquet"
    valid_path = tmp_path / "valid.parquet"

    train_path.write_bytes(b"previous-train")
    valid_path.write_bytes(b"previous-valid")

    original_replace = validation_module.os.replace
    fail_once = {"enabled": True}

    def failing_replace(source: str | Path, destination: str | Path) -> None:
        source_path_obj = Path(source)
        destination_path_obj = Path(destination)

        # Fail while installing the second new output, after the first output
        # has been installed. Backup and rollback operations remain available.
        if (
            fail_once["enabled"]
            and source_path_obj.name.endswith(".tmp.parquet")
            and destination_path_obj == valid_path
        ):
            fail_once["enabled"] = False
            raise OSError("simulated second-output installation failure")

        original_replace(source, destination)

    monkeypatch.setattr(validation_module.os, "replace", failing_replace)

    with pytest.raises(OSError, match="simulated second-output"):
        molecular_holdout_parquet(
            source_path,
            train_path,
            valid_path,
            test_size=0.20,
            random_state=42,
            overwrite=True,
        )

    assert train_path.read_bytes() == b"previous-train"
    assert valid_path.read_bytes() == b"previous-valid"
    assert not list(tmp_path.glob("*.tmp.parquet"))
    assert not list(tmp_path.glob("*.backup.parquet"))