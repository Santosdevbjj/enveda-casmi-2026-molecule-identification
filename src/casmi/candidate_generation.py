from __future__ import annotations

from collections import defaultdict


class CandidateGenerator:

    def __init__(
        self,
        retrieval_index,
    ):
        self.index = retrieval_index

    def generate(
        self,
         ranked_hits,
         top_n=500,

    ):
        if top_n <= 0:
            raise ValueError("top_n deve ser positivo.")

        grouped = defaultdict(float)

        for hit in ranked_hits:

            grouped[
                hit["inchikey14"]
            ] = max(
                grouped[
                    hit["inchikey14"]
                ],
                hit["score"],
            )

        ordered = sorted(
            grouped.items(),
            key=lambda x: -x[1],
        )

        return ordered[:top_n]