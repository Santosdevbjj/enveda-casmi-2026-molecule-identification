from __future__ import annotations

import math
from typing import Any

import numpy as np


FEATURE_NAMES: tuple[str, ...] = (
    "mass_error_ppm",
    "mass_score",
    "cosine_score",
    "spectral_entropy",
    "support_count",
    "support_ratio",
    "query_spectra",
    "candidate_rank",
)

ENHANCED_FEATURE_NAMES: tuple[str, ...] = (
    *FEATURE_NAMES,
    "abs_mass_error_ppm",
    "source_count",
    "has_direct_evidence",
    "formula_match",
)


def _get_numeric_field(
    obj: Any,
    field_name: str,
    default: float = 0.0,
) -> float:
    """Recupera valor numérico de atributo direto ou de dicionários internos de Candidate."""
    value: Any = None
    if isinstance(obj, dict):
        if field_name in obj:
            value = obj[field_name]
        else:
            for dict_key in ("features", "source_scores", "source_ranks"):
                mapping = obj.get(dict_key)
                if isinstance(mapping, dict) and field_name in mapping:
                    value = mapping[field_name]
                    break
    else:
        if hasattr(obj, field_name):
            value = getattr(obj, field_name)
        else:
            for dict_attr in ("features", "source_scores", "source_ranks"):
                mapping = getattr(obj, dict_attr, None)
                if isinstance(mapping, dict) and field_name in mapping:
                    value = mapping[field_name]
                    break

    if value is None or isinstance(value, (bool, np.bool_)):
        return float(default)

    try:
        num = float(value)
    except (TypeError, ValueError, OverflowError):
        return float(default)

    if not math.isfinite(num):
        return float(default)
    return num


def _get_text_field(obj: Any, field_name: str) -> str:
    """Recupera campo textual normalizado (ex.: fórmula molecular ou origem)."""
    if isinstance(obj, dict):
        val = obj.get(field_name)
    else:
        val = getattr(obj, field_name, None)
    if val is None:
        return ""
    text = str(val).strip()
    if text.lower() in {"", "nan", "none", "null"}:
        return ""
    return text


def _resolve_initial_rank(candidate: Any) -> float:
    """Determina o rank inicial positivo do candidato com fallback seguro."""
    initial_rank = _get_numeric_field(candidate, "initial_rank", default=-1.0)
    if initial_rank > 0.0:
        return initial_rank

    candidate_rank = _get_numeric_field(candidate, "candidate_rank", default=-1.0)
    if candidate_rank > 0.0:
        return candidate_rank

    source_ranks = (
        candidate.get("source_ranks")
        if isinstance(candidate, dict)
        else getattr(candidate, "source_ranks", None)
    )
    if isinstance(source_ranks, dict) and source_ranks:
        positive_ranks = [
            float(v)
            for v in source_ranks.values()
            if isinstance(v, (int, float))
            and not isinstance(v, bool)
            and math.isfinite(float(v))
            and float(v) > 0.0
        ]
        if positive_ranks:
            return min(positive_ranks)

    return 0.0


def build_candidate_features(candidate: Any) -> dict[str, float]:
    """Constrói vetor base de features para treinamento e inferência do CandidateRanker."""
    rank_val = _resolve_initial_rank(candidate)

    return {
        "mass_error_ppm": _get_numeric_field(candidate, "mass_error_ppm", 0.0),
        "mass_score": _get_numeric_field(candidate, "mass_score", 0.0),
        "cosine_score": _get_numeric_field(candidate, "cosine_score", 0.0),
        "spectral_entropy": _get_numeric_field(candidate, "spectral_entropy", 0.0),
        "support_count": _get_numeric_field(candidate, "support_count", 0.0),
        "support_ratio": _get_numeric_field(candidate, "support_ratio", 0.0),
        "query_spectra": _get_numeric_field(candidate, "query_spectra", 0.0),
        "candidate_rank": rank_val,
    }


def build_enhanced_candidate_features(
    candidate: Any,
    query_formula: str | None = None,
) -> dict[str, float]:
    """
    Constrói vetor expandido de features incluindo consenso entre fontes,
    erro absoluto em ppm, evidência direta e correspondência de fórmula.
    """
    base = build_candidate_features(candidate)
    abs_ppm = abs(base["mass_error_ppm"])

    source_scores = (
        candidate.get("source_scores")
        if isinstance(candidate, dict)
        else getattr(candidate, "source_scores", None)
    )
    source_ranks = (
        candidate.get("source_ranks")
        if isinstance(candidate, dict)
        else getattr(candidate, "source_ranks", None)
    )

    sources_seen: set[str] = set()
    for mapping in (source_scores, source_ranks):
        if isinstance(mapping, dict):
            for k, v in mapping.items():
                if v is not None and not isinstance(v, bool):
                    sources_seen.add(str(k))

    direct_val = _get_numeric_field(candidate, "direct", default=0.0)
    cosine_val = base["cosine_score"]
    has_direct = 1.0 if (direct_val > 0.0 or cosine_val >= 0.85) else 0.0

    cand_formula = _get_text_field(candidate, "formula")
    q_formula = (query_formula or "").strip()
    if q_formula and cand_formula:
        formula_match = 1.0 if cand_formula == q_formula else 0.0
    else:
        formula_match = 0.0

    return {
        **base,
        "abs_mass_error_ppm": float(abs_ppm),
        "source_count": float(len(sources_seen)),
        "has_direct_evidence": has_direct,
        "formula_match": formula_match,
    }


def build_feature_matrix(
    candidates: list[Any],
    enhanced: bool = False,
    query_formula: str | None = None,
) -> tuple[np.ndarray, list[str]]:
    """Converte uma lista de candidatos em matriz numérica (N, F) e nomes de colunas."""
    names = list(ENHANCED_FEATURE_NAMES if enhanced else FEATURE_NAMES)
    if not candidates:
        return np.empty((0, len(names)), dtype=np.float64), names

    rows: list[list[float]] = []
    for cand in candidates:
        feat_dict = (
            build_enhanced_candidate_features(cand, query_formula=query_formula)
            if enhanced
            else build_candidate_features(cand)
        )
        rows.append([float(feat_dict.get(col, 0.0)) for col in names])

    return np.asarray(rows, dtype=np.float64), names