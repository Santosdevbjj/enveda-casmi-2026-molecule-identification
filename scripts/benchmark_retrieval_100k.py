from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split

from casmi.metrics import (
    mrr_at_k,
    recall_at_k,
)
from casmi.pipeline.ranker_workflow import (
    build_molecule_candidates,
)
from casmi.retrieval_index import (
    RetrievalIndex,
    spectrum_to_feature_vector,
)

RANDOM_STATE = 42


def ndcg_at_k(
    predictions: dict[str, list[str]],
    truth: dict[str, str],
    k: int,
) -> float:

    scores: list[float] = []

    for query_id, target in truth.items():

        score = 0.0

        for rank, candidate in enumerate(
            predictions.get(
                query_id,
                [],
            )[:k],
            start=1,
        ):

            if candidate == target:

                score = (
                    1.0 /
                    math.log2(rank + 1)
                )

                break

        scores.append(score)

    return (
        float(np.mean(scores))
        if scores
        else 0.0
    )


def build_retrieval_index(
    train_df: pd.DataFrame,
) -> RetrievalIndex:

    print(
        "\nGerando vetores..."
    )

    vectors = []

    total = len(train_df)

    for idx, row in enumerate(
        train_df.itertuples(index=False),
        start=1,
    ):

        vectors.append(
            spectrum_to_feature_vector(
                row.ms2_mzs,
                row.ms2_normalized_intensities,
                precursor_mz=getattr(
                    row,
                    "precursor_mz",
                    None,
                ),
            )
        )

        if idx % 10000 == 0:

            print(
                f"{idx:,}/{total:,}"
            )

    matrix = np.vstack(
        vectors
    ).astype(np.float32)

    metadata = pd.DataFrame(
        {
            "inchikey14":
                train_df["inchikey14"]
                .astype(str),

            "normalized_smiles":
                train_df["normalized_smiles"]
                .astype(str),

            "precursor_mz":
                train_df["precursor_mz"],

            "adduct":
                train_df["adduct"],
        }
    )

    print(
        "\nConstruindo RetrievalIndex..."
    )

    return RetrievalIndex(
        matrix,
        metadata,
    )


def evaluate_retrieval(
    train_df: pd.DataFrame,
    validation_df: pd.DataFrame,
    ref_df: pd.DataFrame,
) -> dict[str, float]:

    index = build_retrieval_index(
        train_df
    )

    key_to_smiles = dict(
        zip(
            ref_df["inchikey14"]
            .astype(str),
            ref_df["smiles"]
            .astype(str),
        )
    )

    predictions: dict[
        str,
        list[str]
    ] = {}

    truth: dict[
        str,
        str,
    ] = {}

    groups = validation_df.groupby(
        "inchikey14",
        sort=False,
    )

    total_groups = len(groups)

    print(
        f"\nValidando "
        f"{total_groups:,} moléculas"
    )

    for idx, (
        molecule_id,
        mol_df,
    ) in enumerate(
        groups,
        start=1,
    ):

        target = str(molecule_id)

        truth[target] = target

        candidates = (
            build_molecule_candidates(
                mol_df,
                index,
                key_to_smiles=key_to_smiles,
                max_candidates=500,
            )
        )

        predictions[target] = [
            c.inchikey14
            for c in candidates
        ]

        if idx <= 5:

            print()
            print(
                "TARGET"
            )
            print(target)

            print(
                "NUM_CANDIDATES"
            )
            print(
                len(candidates)
            )

            print(
                "TOP10"
            )
            print(
                predictions[target][:10]
            )

        if idx % 500 == 0:

            print(
                f"{idx:,}/{total_groups:,}"
            )

    hits_500 = sum(
        1
        for query, target
        in truth.items()
        if target
        in predictions.get(
            query,
            [],
        )[:500]
    )

    print()
    print(
        f"Hits@500: "
        f"{hits_500:,}/"
        f"{len(truth):,}"
    )

    return {
        "Recall@25":
            recall_at_k(
                predictions,
                truth,
                25,
            ),

        "Recall@100":
            recall_at_k(
                predictions,
                truth,
                100,
            ),

        "Recall@500":
            recall_at_k(
                predictions,
                truth,
                500,
            ),

        "MRR@25":
            mrr_at_k(
                predictions,
                truth,
                25,
            ),

        "NDCG@25":
            ndcg_at_k(
                predictions,
                truth,
                25,
            ),
    }


def main() -> None:

    print(
        "\n================================="
    )
    print(
        "RETRIEVAL BENCHMARK (100K)"
    )
    print(
        "================================="
    )

    train_path = Path(
        "data/samples/train_100k_spectra.parquet"
    )

    ref_path = Path(
        "data/interim/molecules_ref.parquet"
    )

    print(
        "\nCarregando amostra..."
    )

    train_df = pd.read_parquet(
        train_path
    )

    ref_df = pd.read_parquet(
        ref_path
    )

    print(
        f"Espectros: "
        f"{len(train_df):,}"
    )

    print(
        f"Moléculas: "
        f"{train_df['inchikey14'].nunique():,}"
    )

    train_split, val_split = (
        train_test_split(
            train_df,
            test_size=0.20,
            random_state=RANDOM_STATE,
            shuffle=True,
        )
    )

    train_keys = set(
        train_split["inchikey14"]
        .astype(str)
    )

    val_keys = set(
        val_split["inchikey14"]
        .astype(str)
    )

    overlap = len(
        train_keys.intersection(
            val_keys
        )
    )

    print(
        "Overlap:",
        overlap,
    )

    print(
        "\nTreino:"
        f" {len(train_split):,}"
    )

    print(
        "Validação:"
        f" {len(val_split):,}"
    )

    metrics = evaluate_retrieval(
        train_split,
        val_split,
        ref_df,
    )

    print(
        "\n=========== RESULTADOS ==========="
    )

    print(
        json.dumps(
            metrics,
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()