from __future__ import annotations

from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq


TRAIN_PATH = Path(
    "data/raw/train.parquet"
)

OUTPUT_DIR = Path(
    "data/samples"
)

MOLECULE_SAMPLE_SIZE = 5000
SPECTRA_SAMPLE_SIZE = 100_000

RANDOM_STATE = 42

MOLECULE_COLUMN = "inchikey14"


def build_100k_spectra_sample() -> pd.DataFrame:
    """
    Cria amostra reproduzível de 100k espectros.
    """

    pf = pq.ParquetFile(TRAIN_PATH)

    batches: list[pd.DataFrame] = []

    rows = 0

    print()
    print(
        "Construindo amostra de "
        "100.000 espectros..."
    )

    for rg in range(
        pf.num_row_groups
    ):

        chunk = (
            pf.read_row_group(rg)
            .to_pandas()
        )

        batches.append(chunk)

        rows += len(chunk)

        print(
            f"row_group={rg} "
            f"rows={rows:,}"
        )

        if rows >= (
            SPECTRA_SAMPLE_SIZE * 1.2
        ):
            break

    combined = pd.concat(
        batches,
        ignore_index=True,
    )

    if len(combined) > SPECTRA_SAMPLE_SIZE:

        combined = (
            combined.sample(
                n=SPECTRA_SAMPLE_SIZE,
                random_state=RANDOM_STATE,
            )
            .reset_index(drop=True)
        )

    return combined


def build_5k_molecule_sample() -> pd.DataFrame:
    """
    Cria amostra reproduzível de 5000 moléculas,
    preservando todos os espectros associados.
    """

    pf = pq.ParquetFile(TRAIN_PATH)

    print()
    print(
        "Construindo amostra de "
        "5000 moléculas..."
    )

    for rg in range(
        pf.num_row_groups
    ):

        chunk = (
            pf.read_row_group(rg)
            .to_pandas()
        )

        unique_keys = (
            chunk[MOLECULE_COLUMN]
            .dropna()
            .astype(str)
            .unique()
        )

        print(
            f"row_group={rg} "
            f"molecules={len(unique_keys):,}"
        )

        if len(unique_keys) >= MOLECULE_SAMPLE_SIZE:

            selected_keys = (
                pd.Series(unique_keys)
                .sample(
                    n=MOLECULE_SAMPLE_SIZE,
                    random_state=RANDOM_STATE,
                )
                .tolist()
            )

            return (
                chunk[
                    chunk[
                        MOLECULE_COLUMN
                    ]
                    .astype(str)
                    .isin(selected_keys)
                ]
                .reset_index(drop=True)
            )

    #
    # fallback para datasets menores
    #

    all_chunks = []

    molecule_ids: set[str] = set()

    for rg in range(
        pf.num_row_groups
    ):

        chunk = (
            pf.read_row_group(rg)
            .to_pandas()
        )

        all_chunks.append(chunk)

        molecule_ids.update(
            chunk[
                MOLECULE_COLUMN
            ]
            .astype(str)
            .unique()
        )

    df = pd.concat(
        all_chunks,
        ignore_index=True,
    )

    available = sorted(
        molecule_ids
    )

    sample_size = min(
        MOLECULE_SAMPLE_SIZE,
        len(available),
    )

    selected = (
        pd.Series(available)
        .sample(
            n=sample_size,
            random_state=RANDOM_STATE,
        )
    )

    return (
        df[
            df[
                MOLECULE_COLUMN
            ]
            .astype(str)
            .isin(selected)
        ]
        .reset_index(drop=True)
    )


def save_sample(
    df: pd.DataFrame,
    path: Path,
) -> None:

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    df.to_parquet(
        path,
        index=False,
    )

    print()
    print("Arquivo salvo:")
    print(path)

    print(
        f"Linhas: {len(df):,}"
    )

    if MOLECULE_COLUMN in df.columns:

        print(
            "Moléculas: "
            f"{df[MOLECULE_COLUMN].nunique():,}"
        )


def main() -> None:

    if not TRAIN_PATH.exists():

        raise FileNotFoundError(
            TRAIN_PATH
        )

    print(
        "=" * 60
    )
    print(
        "BUILD BENCHMARK SAMPLES"
    )
    print(
        "=" * 60
    )

    sample_100k = (
        build_100k_spectra_sample()
    )

    save_sample(
        sample_100k,
        OUTPUT_DIR
        / "train_100k_spectra.parquet",
    )

    sample_5k = (
        build_5k_molecule_sample()
    )

    save_sample(
        sample_5k,
        OUTPUT_DIR
        / "train_5k_molecules.parquet",
    )

    print()
    print(
        "=" * 60
    )
    print(
        "Concluído."
    )
    print(
        "=" * 60
    )


if __name__ == "__main__":
    main()