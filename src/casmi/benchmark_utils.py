from __future__ import annotations

from typing import Final

import pandas as pd


DEFAULT_RANDOM_STATE: Final[int] = 42
DEFAULT_MOLECULE_COLUMN: Final[str] = "inchikey14"


def sample_by_molecule(
    df: pd.DataFrame,
    max_molecules: int,
    *,
    molecule_column: str = DEFAULT_MOLECULE_COLUMN,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> pd.DataFrame:
    """
    Seleciona até max_molecules moléculas distintas preservando
    todos os espectros associados a cada molécula.

    A amostragem é reprodutível.
    """

    if not isinstance(df, pd.DataFrame):
        raise TypeError(
            "df deve ser um pandas.DataFrame."
        )

    if molecule_column not in df.columns:
        raise ValueError(
            f"Coluna '{molecule_column}' não encontrada."
        )

    if (
        isinstance(max_molecules, bool)
        or not isinstance(max_molecules, int)
        or max_molecules <= 0
    ):
        raise ValueError(
            "max_molecules deve ser inteiro positivo."
        )

    non_null_col = df[molecule_column].dropna().astype(str)
    molecules = non_null_col.drop_duplicates()

    if len(molecules) <= max_molecules:
        return df.reset_index(drop=True)

    selected = set(
        molecules.sample(
            n=max_molecules,
            random_state=random_state,
        )
    )

    mask = (
        df[molecule_column].notna()
        & df[molecule_column].astype(str).isin(selected)
    )
    return df[mask].reset_index(drop=True)


def sample_by_spectra(
    df: pd.DataFrame,
    max_spectra: int,
    *,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> pd.DataFrame:
    """
    Seleciona aleatoriamente até max_spectra linhas.

    Não preserva agrupamentos por molécula.
    """

    if not isinstance(df, pd.DataFrame):
        raise TypeError(
            "df deve ser um pandas.DataFrame."
        )

    if (
        isinstance(max_spectra, bool)
        or not isinstance(max_spectra, int)
        or max_spectra <= 0
    ):
        raise ValueError(
            "max_spectra deve ser inteiro positivo."
        )

    if len(df) <= max_spectra:
        return df.reset_index(drop=True)

    return (
        df.sample(
            n=max_spectra,
            random_state=random_state,
        )
        .reset_index(drop=True)
    )


def describe_sample(
    df: pd.DataFrame,
    *,
    molecule_column: str = DEFAULT_MOLECULE_COLUMN,
) -> dict[str, int]:
    """
    Gera estatísticas básicas da amostra.
    """

    if not isinstance(df, pd.DataFrame):
        raise TypeError(
            "df deve ser um pandas.DataFrame."
        )

    result: dict[str, int] = {
        "rows": int(len(df)),
    }

    if molecule_column in df.columns:
        result["molecules"] = int(
            df[molecule_column]
            .dropna()
            .astype(str)
            .nunique()
        )

    return result


def print_sample_summary(
    df: pd.DataFrame,
    *,
    title: str | None = None,
    molecule_column: str = DEFAULT_MOLECULE_COLUMN,
) -> None:
    """
    Exibe resumo amigável da amostra usada
    pelo benchmark.
    """

    stats = describe_sample(
        df,
        molecule_column=molecule_column,
    )

    if title:
        print()
        print(title)

    print(
        f"Espectros: {stats['rows']:,}"
    )

    if "molecules" in stats:
        print(
            f"Moléculas: {stats['molecules']:,}"
        )


def benchmark_sample_by_molecule(
    df: pd.DataFrame,
    *,
    max_molecules: int = 5000,
    molecule_column: str = DEFAULT_MOLECULE_COLUMN,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> pd.DataFrame:
    """
    Conveniência para benchmark de retrieval/ranker.
    """

    sampled = sample_by_molecule(
        df,
        max_molecules=max_molecules,
        molecule_column=molecule_column,
        random_state=random_state,
    )

    print_sample_summary(
        sampled,
        title=(
            f"Benchmark por molécula "
            f"({max_molecules:,})"
        ),
        molecule_column=molecule_column,
    )

    return sampled


def benchmark_sample_by_spectra(
    df: pd.DataFrame,
    *,
    max_spectra: int = 100_000,
    molecule_column: str = DEFAULT_MOLECULE_COLUMN,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> pd.DataFrame:
    """
    Conveniência para benchmark baseado em espectros.
    """

    sampled = sample_by_spectra(
        df,
        max_spectra=max_spectra,
        random_state=random_state,
    )

    print_sample_summary(
        sampled,
        title=(
            f"Benchmark por espectro "
            f"({max_spectra:,})"
        ),
        molecule_column=molecule_column,
    )

    return sampled