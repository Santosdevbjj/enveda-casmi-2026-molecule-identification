from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable


@dataclass
class Candidate:
    """
    Representa um candidato molecular.
    """

    smiles: str
    inchikey14: str
    exact_mass: float

    source_scores: dict[str, float] = field(
        default_factory=dict
    )

    source_ranks: dict[str, int] = field(
        default_factory=dict
    )

    features: dict[str, float] = field(
        default_factory=dict
    )

    final_score: float = 0.0


def merge_candidates(
    candidate_groups: Iterable[Iterable[Candidate]],
) -> list[Candidate]:
    """
    Une candidatos provenientes de múltiplas fontes.

    Deduplicação baseada em InChIKey14.
    """

    merged: dict[str, Candidate] = {}

    for group in candidate_groups:

        for candidate in group:

            key = candidate.inchikey14.strip()

            if not key:
                continue

            current = merged.get(key)

            if current is None:

                merged[key] = candidate

                continue

            current.source_scores.update(
                candidate.source_scores
            )

            current.source_ranks.update(
                candidate.source_ranks
            )

            current.features.update(
                candidate.features
            )

    return list(
        merged.values()
    )


def reciprocal_rank_fusion(
    candidates: list[Candidate],
    *,
    weights: dict[str, float],
    constant: int = 60,
) -> list[Candidate]:
    """
    Aplica Reciprocal Rank Fusion (RRF).

    score = sum(
        weight / (constant + rank)
    )
    """

    if constant <= 0:
        raise ValueError(
            "constant precisa ser positivo."
        )

    for candidate in candidates:

        score = 0.0

        for source, rank in candidate.source_ranks.items():

            if rank <= 0:
                continue

            score += (
                weights.get(source, 1.0)
                / (constant + rank)
            )

        candidate.final_score = score

    return sorted(
        candidates,
        key=lambda item: (
            -item.final_score,
            item.inchikey14,
        ),
    )
