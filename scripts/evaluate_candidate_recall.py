from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from casmi.metrics import (
    mrr_at_k,
    recall_at_k,
)
from casmi.retrieval_index import RetrievalIndex


def dcg_at_k(
    ranked_candidates: list[str],
    target: str,
    k: int,
) -> float:

    for rank, candidate in enumerate(
        ranked_candidates[:k],
        start=1,
    ):
        if candidate == target:
            return 1.0 / __import__("math").log2(
                rank + 1
            )

    return 0.0


def ndcg_at_k(
    predictions: dict[str, list[str]],
    truth: dict[str, str],
    k: int,
) -> float:

    scores = []

    for molecule_id, target in truth.items():

        predicted = predictions.get(
            molecule_id,
            [],
        )

        dcg = dcg_at_k(
            predicted,
            target,
            k,
        )

        scores.append(dcg)

    return float(
        sum(scores) / len(scores)
    )


def evaluate(
    predictions: dict[str, list[str]],
    truth: dict[str, str],
) -> dict[str, float]:

    return {
        "recall_at_25": recall_at_k(
            predictions,
            truth,
            25,
        ),
        "recall_at_100": recall_at_k(
            predictions,
            truth,
            100,
        ),
        "recall_at_500": recall_at_k(
            predictions,
            truth,
            500,
        ),
        "mrr_at_25": mrr_at_k(
            predictions,
            truth,
            25,
        ),
        "ndcg_at_25": ndcg_at_k(
            predictions,
            truth,
            25,
        ),
    }


def main() -> None:

    validation_path = Path(
        "data/processed/validation.parquet"
    )

    retrieval_index_path = Path(
        "artifacts/retrieval_index"
    )

    validation_df = pd.read_parquet(
        validation_path
    )

    index = RetrievalIndex.load(
        retrieval_index_path
    )

    predictions = {}
    truth = {}

    for row in validation_df.itertuples():

        molecule_id = str(
            row.molecule_id
        )

        vector = row.feature_vector

        hits = index.search(
            vector,
            top_k=500,
        )

        predictions[
            molecule_id
        ] = [
            hit["inchikey14"]
            for hit in hits
        ]

        truth[molecule_id] = (
            row.inchikey14
        )

    metrics = evaluate(
        predictions,
        truth,
    )

    print(
        json.dumps(
            metrics,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()