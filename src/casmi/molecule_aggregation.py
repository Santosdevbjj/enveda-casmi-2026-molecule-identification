from __future__ import annotations

import math
from typing import Any

import numpy as np


def _get_val(item: dict[str, Any], key: str, default: float = 0.0) -> float:
    val = item.get(key, default)
    if val is None or isinstance(val, bool):
        return float(default)
    try:
        num = float(val)
    except (TypeError, ValueError):
        return float(default)
    return float(num) if math.isfinite(num) else float(default)


def aggregate_molecule_candidates(
    per_spectrum_hits: list[list[dict[str, Any]]],
    max_pool: int = 100,
) -> list[dict[str, Any]]:
    """
    Agrega listas de candidatos vindas de múltiplos espectros de um mesmo molecule_id.

    Retorna uma lista deduplicada por `inchikey14`, pronta para gerar features
    e passar para `CandidateRanker.rerank_candidates(...)`.
    """
    total_spectra = len(per_spectrum_hits)
    if total_spectra == 0:
        return []

    grouped: dict[str, dict[str, Any]] = {}

    for spec_hits in per_spectrum_hits:
        if not spec_hits:
            continue

        # Garante rank 1-based dentro de cada espectro
        seen_in_this_spectrum: set[str] = set()

        for pos, hit in enumerate(spec_hits, start=1):
            key14 = str(hit.get("inchikey14") or "").strip()
            if not key14 or key14 in seen_in_this_spectrum:
                continue
            seen_in_this_spectrum.add(key14)

            rank_in_spec = _get_val(hit, "candidate_rank", default=float(pos))
            if rank_in_spec <= 0.0:
                rank_in_spec = float(pos)

            score = _get_val(hit, "score", 0.0)
            cosine = _get_val(hit, "cosine_score", 0.0)
            mass_sc = _get_val(hit, "mass_score", 0.0)

            raw_ppm = hit.get("mass_error_ppm")
            abs_ppm = (
                abs(float(raw_ppm))
                if raw_ppm is not None and math.isfinite(float(raw_ppm))
                else 9999.0
            )
            signed_ppm = (
                float(raw_ppm)
                if raw_ppm is not None and math.isfinite(float(raw_ppm))
                else 0.0
            )

            entry = grouped.get(key14)
            if entry is None:
                grouped[key14] = {
                    "inchikey14": key14,
                    "smiles": str(hit.get("smiles") or "").strip(),
                    "formula": str(hit.get("formula") or "").strip(),
                    "exact_mass": _get_val(hit, "exact_mass", 0.0),
                    "scores": [score],
                    "cosines": [cosine],
                    "mass_scores": [mass_sc],
                    "ranks": [rank_in_spec],
                    "signed_ppms": [signed_ppm],
                    "abs_ppms": [abs_ppm],
                    "best_score": score,
                    "best_cosine": cosine,
                    "best_mass_score": mass_sc,
                    "best_rank": rank_in_spec,
                    "best_signed_ppm": signed_ppm,
                    "best_abs_ppm": abs_ppm,
                }
            else:
                entry["scores"].append(score)
                entry["cosines"].append(cosine)
                entry["mass_scores"].append(mass_sc)
                entry["ranks"].append(rank_in_spec)
                entry["signed_ppms"].append(signed_ppm)
                entry["abs_ppms"].append(abs_ppm)

                if not entry["smiles"] and hit.get("smiles"):
                    entry["smiles"] = str(hit.get("smiles") or "").strip()
                if not entry["formula"] and hit.get("formula"):
                    entry["formula"] = str(hit.get("formula") or "").strip()

                if score > entry["best_score"]:
                    entry["best_score"] = score
                    if hit.get("smiles"):
                        entry["smiles"] = str(hit.get("smiles") or "").strip()
                if cosine > entry["best_cosine"]:
                    entry["best_cosine"] = cosine
                if mass_sc > entry["best_mass_score"]:
                    entry["best_mass_score"] = mass_sc
                if rank_in_spec < entry["best_rank"]:
                    entry["best_rank"] = rank_in_spec
                if abs_ppm < entry["best_abs_ppm"]:
                    entry["best_abs_ppm"] = abs_ppm
                    entry["best_signed_ppm"] = signed_ppm

    aggregated: list[dict[str, Any]] = []
    for key14, entry in grouped.items():
        support_count = len(entry["scores"])
        support_ratio = float(support_count) / float(total_spectra)
        mean_score = float(np.mean(entry["scores"]))
        mean_cosine = float(np.mean(entry["cosines"]))

        # Score agregado combinado para pré-ordenação antes do ranker
        agg_score = (
            0.55 * entry["best_score"]
            + 0.25 * mean_score
            + 0.20 * support_ratio
        )

        best_ppm = (
            entry["best_signed_ppm"]
            if entry["best_abs_ppm"] < 9999.0
            else 0.0
        )

        aggregated.append(
            {
                "inchikey14": key14,
                "smiles": entry["smiles"],
                "formula": entry["formula"],
                "exact_mass": entry["exact_mass"],
                "mass_error_ppm": best_ppm,
                "mass_score": entry["best_mass_score"],
                "cosine_score": max(entry["best_cosine"], mean_cosine),
                "spectral_entropy": 0.0,
                "support_count": float(support_count),
                "support_ratio": float(support_ratio),
                "query_spectra": float(total_spectra),
                "initial_rank": float(entry["best_rank"]),
                "candidate_rank": float(entry["best_rank"]),
                "score": float(agg_score),
                "source_scores": {
                    "best_score": float(entry["best_score"]),
                    "mean_score": float(mean_score),
                    "support_ratio": float(support_ratio),
                },
                "source_ranks": {
                    "best_spectrum_rank": float(entry["best_rank"]),
                },
            }
        )

    aggregated.sort(
        key=lambda item: (
            -item["score"],
            -item["support_count"],
            item["inchikey14"],
            item["candidate_rank"],
        )
    )

    pool = aggregated[:max_pool]
    for idx, cand in enumerate(pool, start=1):
        cand["candidate_rank"] = float(idx)
        cand["initial_rank"] = float(idx)

    return pool

    pool = aggregated[:max_pool]
    for idx, cand in enumerate(pool, start=1):
        cand["candidate_rank"] = float(idx)
        cand["initial_rank"] = float(idx)

    return pool