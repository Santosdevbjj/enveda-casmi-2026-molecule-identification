from __future__ import annotations

from collections.abc import Iterable
from collections.abc import Mapping
from typing import Any


PredictionMapping = Mapping[Any, Iterable]
TruthMapping = Mapping[Any, Any]


def _validate_k(k: int) -> None:
    """
    Valida o cutoff utilizado pelas métricas.
    """

    if isinstance(k, bool) or not isinstance(k, int):
        raise TypeError(
            "k precisa ser um número inteiro."
        )

    if k <= 0:
        raise ValueError(
            "k precisa ser maior que zero."
        )


def _as_candidate_list(
    ranked_keys,
) -> list:
    """
    Converte uma sequência de candidatos
    em uma lista.
    """

    if ranked_keys is None:
        return []

    if isinstance(
        ranked_keys,
        (
            str,
            bytes,
            Mapping,
        ),
    ):
        raise TypeError(
            "A lista de candidatos precisa "
            "ser uma sequência ou iterável "
            "de identificadores."
        )

    if not isinstance(
        ranked_keys,
        Iterable,
    ):
        raise TypeError(
            "Os candidatos precisam ser "
            "iteráveis."
        )

    return list(ranked_keys)


def reciprocal_rank_at_k(
    ranked_keys,
    true_key,
    k: int = 25,
) -> float:
    """
    Calcula Reciprocal Rank@K.

    Retorna:

        1 / rank

    quando o candidato correto aparece
    dentro das primeiras posições.
    """

    _validate_k(k)

    candidates = _as_candidate_list(
        ranked_keys
    )

    for rank, candidate_key in enumerate(
        candidates[:k],
        start=1,
    ):
        if candidate_key == true_key:
            return float(
                1.0 / rank
            )

    return 0.0


def _validate_prediction_inputs(
    predictions,
    truth,
) -> None:
    """
    Valida entradas das métricas agregadas.
    """

    if not isinstance(
        predictions,
        Mapping,
    ):
        raise TypeError(
            "predictions precisa ser "
            "um mapeamento."
        )

    if not isinstance(
        truth,
        Mapping,
    ):
        raise TypeError(
            "truth precisa ser "
            "um mapeamento."
        )

    if not truth:
        raise ValueError(
            "truth não pode estar vazio."
        )

    for molecule_id, target in truth.items():

        if target is None:

            raise ValueError(
                f"Molécula '{molecule_id}' "
                f"possui alvo inválido."
            )


def mrr_at_k(
    predictions: PredictionMapping,
    truth: TruthMapping,
    k: int = 25,
) -> float:
    """
    Mean Reciprocal Rank@K.
    """

    _validate_k(k)

    _validate_prediction_inputs(
        predictions,
        truth,
    )

    scores = []

    for molecule_id, true_key in truth.items():

        score = reciprocal_rank_at_k(
            predictions.get(
                molecule_id,
                [],
            ),
            true_key,
            k,
        )

        scores.append(score)

    return float(
        sum(scores) / len(scores)
    )


def recall_at_k(
    predictions: PredictionMapping,
    truth: TruthMapping,
    k: int = 25,
) -> float:
    """
    Candidate Recall@K.

    Mede a proporção de moléculas
    recuperadas entre os primeiros
    K candidatos.
    """

    _validate_k(k)

    _validate_prediction_inputs(
        predictions,
        truth,
    )

    recovered = 0

    for molecule_id, true_key in truth.items():

        candidates = _as_candidate_list(
            predictions.get(
                molecule_id,
                [],
            )
        )

        if true_key in candidates[:k]:
            recovered += 1

    return float(
        recovered / len(truth)
    )