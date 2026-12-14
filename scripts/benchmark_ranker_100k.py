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
from casmi.models.ranker import (
    CandidateRanker,
)
from casmi.pipeline.ranker_workflow import (
    RANKER_FEATURE_NAMES,
    build_training_table,
)
from casmi.retrieval_index import (
    RetrievalIndex,
    spectrum_to_feature_vector,
)

RANDOM_STATE = 42
MAX_CANDIDATES = 100


def ndcg_at_k(
    predictions: dict[str, list[str]],
    truth: dict[str, str],
    k: int,
) -> float:

    scores = []

    for query_id, target in truth.items():

        dcg = 0.0

        for rank, candidate in enumerate(
            predictions.get(query_id, [])[:k],
            start=1,
        ):

            if candidate == target:

                dcg = (
                    1.0 /
                    math.log2(rank + 1)
                )

                break

        scores.append(dcg)

    return (
        float(np.mean(scores))
        if scores
        else 0.0
    )


def build_index(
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
                f"Vetores: "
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


def build_grouped_queries(
    df: pd.DataFrame,
) -> list[
    tuple[
        str,
        str,
        pd.DataFrame,
    ]
]:

    groups = []

    for inchikey14, grp in (
        df.groupby(
            "inchikey14",
            sort=False,
        )
    ):

        groups.append(
            (
                str(inchikey14),
                str(inchikey14),
                grp,
            )
        )

    return groups


def evaluate_ranker_predictions(
    ranker: CandidateRanker,
    validation_table: pd.DataFrame,
    truth: dict[str, str],
) -> dict[str, float]:

    scored = validation_table.copy()

    scored["rank_score"] = (
        ranker.predict_scores(
            scored
        )
    )

    predictions = {}

    for idx, (
        query_id,
        grp,
    ) in enumerate(
        scored.groupby(
            "query_id",
            sort=False,
        ),
        start=1,
    ):

        ranked = grp.sort_values(
            [
                "rank_score",
                "inchikey14",
            ],
            ascending=[
                False,
                True,
            ],
        )

        predictions[
            str(query_id)
        ] = (
            ranked[
                "inchikey14"
            ]
            .drop_duplicates()
            .astype(str)
            .tolist()
        )

        if idx <= 5:

            print()
            print("QUERY")
            print(query_id)

            print("TARGET")
            print(
                truth.get(
                    str(query_id)
                )
            )

            print("TOP10")
            print(
                predictions[
                    str(query_id)
                ][:10]
            )

    hits_500 = sum(
        1
        for query_id, target
        in truth.items()
        if target in predictions.get(
            query_id,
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
        "\n========================================"
    )
    print(
        "RANKER BENCHMARK (100K ESPECTROS)"
    )
    print(
        "========================================"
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
        f"\nTreino: "
        f"{len(train_split):,}"
    )

    print(
        f"Validação: "
        f"{len(val_split):,}"
    )

    index = build_index(
        train_split
    )

    key_to_smiles = dict(
        zip(
            ref_df["inchikey14"]
            .astype(str),
            ref_df["smiles"]
            .astype(str),
        )
    )

    train_groups = (
        build_grouped_queries(
            train_split
        )
    )

    val_groups = (
        build_grouped_queries(
            val_split
        )
    )

    truth = {
        query_id: target
        for query_id, target, _
        in val_groups
    }

    print(
        "\nConstruindo tabela de treino..."
    )

    train_table = (
        build_training_table(
            train_groups,
            index,
            key_to_smiles=key_to_smiles,
            max_candidates=MAX_CANDIDATES,
        )
    )

    print(
        "\nConstruindo tabela de validação..."
    )

    val_table = (
        build_training_table(
            val_groups,
            index,
            key_to_smiles=key_to_smiles,
            max_candidates=MAX_CANDIDATES,
        )
    )

    print(
        f"Train rows: "
        f"{len(train_table):,}"
    )

    print(
        f"Validation rows: "
        f"{len(val_table):,}"
    )

    if train_table.empty:

        raise RuntimeError(
            "Tabela de treino vazia."
        )

    if (
        train_table["is_correct"]
        .nunique()
        < 2
    ):

        raise RuntimeError(
            "Treino sem duas classes."
        )

    print(
        "\nTreinando CandidateRanker..."
    )

    ranker = (
        CandidateRanker.create(
            RANKER_FEATURE_NAMES,
            random_state=RANDOM_STATE,
        )
    )

    ranker.fit(
        train_table,
        target_column="is_correct",
    )

    print(
        "\nExecutando benchmark..."
    )

    metrics = (
        evaluate_ranker_predictions(
            ranker,
            val_table,
            truth,
        )
    )

    print(
        "\n============= RESULTADOS ============="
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