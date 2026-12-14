from pathlib import Path
from typing import Iterator, Literal, Sequence

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


DatasetKind = Literal["train", "test"]


REQUIRED_TRAIN = {
    "ingest_lib",
    "normalized_smiles",
    "inchikey",
    "inchikey14",
    "molecular_formula",
    "ionization_mode",
    "instrument_type",
    "adduct",
    "adduct_orig",
    "precursor_mz",
    "precursor_error_ppm",
    "ms2_mzs",
    "ms2_normalized_intensities",
    "num_peaks",
    "base_peak_intensity",
    "collision_energy_ev",
    "collision_energy_orig",
    "collision_energy_orig_units",
}


REQUIRED_TEST = {
    "molecule_id",
    "spectrum_id",
    "ms2_mzs",
    "ms2_normalized_intensities",
    "base_peak_intensity",
    "adduct",
    "ionization_mode",
    "instrument_type",
    "precursor_mz",
    "collision_energy_orig",
    "collision_energy_ev",
    "collision_energy_orig_units",
}


def _validate_file(path: str | Path) -> Path:
    """Validate and normalize the path to a Parquet file."""

    if not isinstance(path, (str, Path)):
        raise TypeError(
            "path precisa ser uma string ou pathlib.Path."
        )

    path = Path(path).expanduser()

    if not path.exists():
        raise FileNotFoundError(
            f"Arquivo não encontrado: {path}"
        )

    if not path.is_file():
        raise ValueError(
            f"O caminho não aponta para um arquivo: {path}"
        )

    if path.suffix.lower() != ".parquet":
        raise ValueError(
            f"Formato inválido. Esperado .parquet: {path}"
        )

    return path


def _validate_columns(
    columns: Sequence[str] | None,
    available_columns: set[str] | None = None,
) -> list[str] | None:
    """
    Validate a requested column sequence.

    When available_columns is provided, also check whether
    every requested column exists in the Parquet schema.
    """

    if columns is None:
        return None

    if isinstance(columns, (str, bytes)):
        raise TypeError(
            "columns deve ser uma sequência de nomes de colunas, "
            "não uma string."
        )

    try:
        selected_columns = list(columns)
    except TypeError as exc:
        raise TypeError(
            "columns precisa ser uma sequência de nomes de colunas."
        ) from exc

    if not selected_columns:
        raise ValueError(
            "columns não pode ser uma sequência vazia."
        )

    if any(
        not isinstance(column, str) or not column.strip()
        for column in selected_columns
    ):
        raise ValueError(
            "Todos os nomes em columns precisam ser strings "
            "não vazias."
        )

    if len(selected_columns) != len(set(selected_columns)):
        raise ValueError(
            "columns não pode conter nomes repetidos."
        )

    if available_columns is not None:
        missing = sorted(
            set(selected_columns) - available_columns
        )

        if missing:
            raise ValueError(
                f"Colunas inexistentes no Parquet: {missing}"
            )

    return selected_columns


def _validate_batch_size(batch_size: int) -> None:
    """Validate the requested batch size."""

    if (
        not isinstance(batch_size, int)
        or isinstance(batch_size, bool)
    ):
        raise TypeError(
            "batch_size precisa ser um número inteiro."
        )

    if batch_size <= 0:
        raise ValueError(
            "batch_size precisa ser maior que zero."
        )


def read_parquet(
    path: str | Path,
    columns: Sequence[str] | None = None,
    filters: list | None = None,
) -> pd.DataFrame:
    """
    Read a Parquet file into a pandas DataFrame.

    Parameters
    ----------
    path:
        Path to the Parquet file.

    columns:
        Optional sequence of columns to read.

    filters:
        Optional PyArrow/Pandas-compatible row filters.

    Notes
    -----
    This function loads the selected data into memory.

    For large datasets, prefer iter_parquet_batches()
    or iter_parquet_record_batches().
    """

    path = _validate_file(path)

    parquet_file = pq.ParquetFile(path)

    available_columns = set(
        parquet_file.schema_arrow.names
    )

    selected_columns = _validate_columns(
        columns=columns,
        available_columns=available_columns,
    )

    if filters is not None and not isinstance(filters, list):
        raise TypeError(
            "filters precisa ser uma lista ou None."
        )

    return pd.read_parquet(
        path,
        engine="pyarrow",
        columns=selected_columns,
        filters=filters,
    )


def iter_parquet_record_batches(
    path: str | Path,
    batch_size: int = 50_000,
    columns: Sequence[str] | None = None,
) -> Iterator[pa.RecordBatch]:
    """
    Read a Parquet file incrementally using Arrow RecordBatches.

    Unlike the Pandas iterator, this function keeps each batch
    in Arrow format, avoiding unnecessary DataFrame conversions.

    This is particularly useful for large datasets and
    memory-efficient processing.

    Parameters
    ----------
    path:
        Path to the Parquet file.

    batch_size:
        Maximum number of rows requested per batch.

    columns:
        Optional sequence of columns to read.

    Yields
    ------
    pyarrow.RecordBatch
        One Arrow batch at a time.
    """

    path = _validate_file(path)

    _validate_batch_size(batch_size)

    parquet_file = pq.ParquetFile(path)

    available_columns = set(
        parquet_file.schema_arrow.names
    )

    selected_columns = _validate_columns(
        columns=columns,
        available_columns=available_columns,
    )

    yield from parquet_file.iter_batches(
        batch_size=batch_size,
        columns=selected_columns,
    )


def iter_parquet_batches(
    path: str | Path,
    batch_size: int = 50_000,
    columns: Sequence[str] | None = None,
) -> Iterator[pd.DataFrame]:
    """
    Read a Parquet file incrementally in Pandas batches.

    Each iteration returns one pandas DataFrame.

    Parameters
    ----------
    path:
        Path to the Parquet file.

    batch_size:
        Maximum number of rows requested per batch.

    columns:
        Optional sequence of columns to read.

    Yields
    ------
    pd.DataFrame
        One batch of records at a time.

    Notes
    -----
    For large datasets, prefer iter_parquet_record_batches()
    when Pandas functionality is not required.
    """

    for batch in iter_parquet_record_batches(
        path=path,
        batch_size=batch_size,
        columns=columns,
    ):
        yield batch.to_pandas()


def validate_schema(
    df: pd.DataFrame,
    kind: DatasetKind,
) -> None:
    """
    Validate the required columns for a train or test DataFrame.

    Additional columns are allowed.
    """

    if not isinstance(df, pd.DataFrame):
        raise TypeError(
            "df precisa ser um pandas DataFrame."
        )

    if kind not in ("train", "test"):
        raise ValueError(
            f"Tipo inválido: {kind}. "
            "Utilize 'train' ou 'test'."
        )

    required = (
        REQUIRED_TRAIN
        if kind == "train"
        else REQUIRED_TEST
    )

    missing = sorted(
        required - set(df.columns)
    )

    if missing:
        raise ValueError(
            f"Colunas ausentes em {kind}: {missing}"
        )


def inspect_frame(
    df: pd.DataFrame,
    name: str,
) -> dict:
    """
    Return a compact structural summary of a DataFrame.

    The identity column is selected using the following priority:
    molecule_id, then inchikey14.
    """

    if not isinstance(df, pd.DataFrame):
        raise TypeError(
            "df precisa ser um pandas DataFrame."
        )

    if not isinstance(name, str) or not name.strip():
        raise ValueError(
            "name precisa ser uma string não vazia."
        )

    identity_column = (
        "molecule_id"
        if "molecule_id" in df.columns
        else "inchikey14"
        if "inchikey14" in df.columns
        else None
    )

    return {
        "name": name,
        "rows": int(len(df)),
        "columns": list(df.columns),
        "nulls": df.isna().sum().to_dict(),
        "identity_column": identity_column,
        "molecule_count": (
            int(df[identity_column].nunique())
            if identity_column is not None
            else None
        ),
        "spectrum_count": (
            int(df["spectrum_id"].nunique())
            if "spectrum_id" in df.columns
            else None
        ),
    }
