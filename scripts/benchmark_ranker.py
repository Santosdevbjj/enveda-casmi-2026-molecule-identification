from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd

from casmi.baseline_pipeline import (
    split_train_by_inchikey14,
)
from casmi.metrics import (
    mrr_at_k,
    recall_at_k,
)
from casmi.pipeline.ranker_workflow import (
    RANKER_FEATURE_NAMES,
    build_training_table,
)
from casmi.models.ranker import (
    CandidateRanker,
)
from casmi.retrieval_index import (
    RetrievalIndex,
    spectrum_to_feature_vector,
)


def ndcg_at_k(
    predictions,
    truth,
    k,
):

    scores = []

    for mol_id, target in truth.items():

        score = 0.0

        for rank, candidate in enumerate(
            predictions.get(
                mol_id,
                [],
            )[:k],
            start=1,
        ):
            if candidate == target:
                score = (
                    1.0
                    / math.log2(
                        rank + 1
                    )
                )
                break

        scores.append(score)

    return float(np.mean(scores))


def main():

    train_df = pd.read_parquet(
        "data/raw/train.parquet"
    )

    ref_df = pd.read_parquet(
        "data/interim/molecules_ref.parquet"
    )

    train_split, val_split = (
        split_train_by_inchikey14(
            train_df,
            test_size=0.2,
            random_state=42,
        )
    )

    key_to_smiles = dict(
        zip(
            ref_df["inchikey14"],
            ref_df["smiles"],
        )
    )

    vectors = np.vstack(
        [
            spectrum_to_feature_vector(
                row.ms2_mzs,
                row.ms2_normalized_intensities,
                precursor_mz=row.precursor_mz,
            )
            for row in train_split.itertuples()
        ]
    ).astype(np.float32)

    metadata = pd.DataFrame(
        {
            "inchikey14":
                train_split["inchikey14"].astype(str),
            "normalized_smiles":
                train_split["normalized_smiles"].astype(str),
            "exact_mass":
                train_split.get(
                    "exact_mass",
                    pd.Series(
                        np.zeros(
                            len(train_split)
                        )
                    ),
                ),
            "precursor_mz":
                train_split["precursor_mz"],
            "adduct":
                train_split["adduct"],
        }
    )

    index = RetrievalIndex(
        vectors,
        metadata,
    )

    train_groups = []
    val_groups = []

    truth = {}

    for mol_id, grp in (
        train_split.groupby(
            "molecule_id",
            sort=False,
        )
    ):
        train_groups.append(
            (
                str(mol_id),
                str(grp["inchikey14"].iloc[0]),
                grp,
            )
        )

    for mol_id, grp in (
        val_split.groupby(
            "molecule_id",
            sort=False,
        )
    ):
        target = str(
            grp["inchikey14"].iloc[0]
        )

        truth[
            str(mol_id)
        ] = target

        val_groups.append(
            (
                str(mol_id),
                target,
                grp,
            )
        )

    train_table = (
        build_training_table(
            train_groups,
            index,
            key_to_smiles=key_to_smiles,
            max_candidates=500,
        )
    )

    val_table = (
        build_training_table(
            val_groups,
            index,
            key_to_smiles=key_to_smiles,
            max_candidates=500,
        )
    )

    ranker = CandidateRanker.create(
        RANKER_FEATURE_NAMES
    )

    ranker.fit(
        train_table,
        target_column="is_correct",
    )

    val_table = val_table.copy()

    val_table["rank_score"] = (
        ranker.predict_scores(
            val_table
        )
    )

    predictions = {}

    for mol_id, grp in (
        val_table.groupby(
            "query_id",
            sort=False,
        )
    ):

        ordered = (
            grp.sort_values(
                [
                    "rank_score",
                    "inchikey14",
                ],
                ascending=[
                    False,
                    True,
                ],
            )
        )

        predictions[
            str(mol_id)
        ] = (
            ordered[
                "inchikey14"
            ]
            .drop_duplicates()
            .tolist()
        )

    metrics = {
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

    print(
        json.dumps(
            metrics,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()