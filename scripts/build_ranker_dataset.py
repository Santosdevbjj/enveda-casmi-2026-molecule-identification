from __future__ import annotations

from pathlib import Path

import pandas as pd

from casmi.candidate_features import (
    build_candidate_features,
)


def build_ranker_dataset(
    validation_set,
    generator,
    output_path: str | Path = "artifacts/ranker/train.parquet",
) -> pd.DataFrame:
    """
    Gera dataset supervisionado para treinamento do ranker.

    Cada linha representa:

        (molécula, candidato)

    com:

        features + label
    """

    rows: list[dict] = []

    for molecule in validation_set:

        candidates = generator.generate(molecule)

        target_key14 = str(molecule.target)

        for candidate in candidates:

            feature_row = build_candidate_features(candidate)

            feature_row["label"] = int(
                candidate.inchikey14 == target_key14
            )

            rows.append(feature_row)

    dataset = pd.DataFrame(rows)

    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    dataset.to_parquet(
        output_path,
        index=False,
    )

    return dataset