from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from casmi.candidate_features import build_feature_matrix
from casmi.ranker import CandidateRanker
from casmi.retrieval_index import RetrievalIndex


_CANDIDATE_COLUMNS: tuple[str, ...] = (
    "inchikey14",
    "inchikey",
    "normalized_smiles",
    "smiles",
    "molecular_formula",
    "formula",
    "precursor_mz",
    "exact_mass",
    "adduct",
    "ionization_mode",
    "ms2_mzs",
    "ms2_normalized_intensities",
)


def _clean_str(val: Any) -> str:
    if val is None:
        return ""
    try:
        if pd.isna(val):
            return ""
    except (TypeError, ValueError):
        pass
    s = str(val).strip()
    return "" if s.lower() in {"", "nan", "none", "null"} else s


def _normalize_schema_columns(df: pd.DataFrame) -> pd.DataFrame:
    if "formula" not in df.columns and "molecular_formula" in df.columns:
        df["formula"] = df["molecular_formula"]
    if "smiles" not in df.columns and "normalized_smiles" in df.columns:
        df["smiles"] = df["normalized_smiles"]
    if "inchikey14" not in df.columns and "inchikey" in df.columns:
        df["inchikey14"] = df["inchikey"].astype(str).str.strip().str[:14]
    if "inchikey14" in df.columns:
        df["inchikey14"] = df["inchikey14"].map(_clean_str)
    else:
        df["inchikey14"] = pd.Series(dtype="str")
    return df


def compute_mrr_at_k(ranked_keys: list[str], target_key: str, k: int = 25) -> float:
    if not target_key or k <= 0:
        return 0.0
    for rank_idx, key in enumerate(ranked_keys[:k], start=1):
        if key == target_key:
            return 1.0 / float(rank_idx)
    return 0.0


def compute_ndcg_at_k(ranked_keys: list[str], target_key: str, k: int = 25) -> float:
    if not target_key or k <= 0:
        return 0.0
    for rank_idx, key in enumerate(ranked_keys[:k], start=1):
        if key == target_key:
            return 1.0 / math.log2(rank_idx + 1)
    return 0.0


def compute_recall_at_k(ranked_keys: list[str], target_key: str, k: int = 25) -> float:
    if not target_key or k <= 0:
        return 0.0
    return 1.0 if target_key in set(ranked_keys[:k]) else 0.0


def _get_val(item: dict[str, Any], key: str, default: float = 0.0) -> float:
    val = item.get(key, default)
    if val is None or isinstance(val, bool):
        return float(default)
    try:
        num = float(val)
    except (TypeError, ValueError):
        return float(default)
    return float(num) if np.isfinite(num) else float(default)


def aggregate_molecule_candidates(
    per_spectrum_hits: list[list[dict[str, Any]]],
    max_pool: int = 100,
) -> list[dict[str, Any]]:
    total_spectra = len(per_spectrum_hits)
    if total_spectra == 0:
        return []

    grouped: dict[str, dict[str, Any]] = {}

    for spec_hits in per_spectrum_hits:
        if not spec_hits:
            continue
        seen_in_spectrum: set[str] = set()
        for pos, hit in enumerate(spec_hits, start=1):
            key14 = _clean_str(hit.get("inchikey14"))
            if not key14 or key14 in seen_in_spectrum:
                continue
            seen_in_spectrum.add(key14)

            rank_in_spec = _get_val(hit, "candidate_rank", default=float(pos))
            if rank_in_spec <= 0.0:
                rank_in_spec = float(pos)

            score = _get_val(hit, "score", 0.0)
            cosine = _get_val(hit, "cosine_score", 0.0)
            mass_sc = _get_val(hit, "mass_score", 0.0)

            raw_ppm = hit.get("mass_error_ppm")
            has_ppm = raw_ppm is not None and np.isfinite(float(raw_ppm))
            abs_ppm = abs(float(raw_ppm)) if has_ppm else 9999.0
            signed_ppm = float(raw_ppm) if has_ppm else 0.0

            entry = grouped.get(key14)
            if entry is None:
                grouped[key14] = {
                    "inchikey14": key14,
                    "smiles": _clean_str(hit.get("smiles")),
                    "formula": _clean_str(hit.get("formula")),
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
                    entry["smiles"] = _clean_str(hit.get("smiles"))
                if not entry["formula"] and hit.get("formula"):
                    entry["formula"] = _clean_str(hit.get("formula"))

                if score > entry["best_score"]:
                    entry["best_score"] = score
                    if hit.get("smiles"):
                        entry["smiles"] = _clean_str(hit.get("smiles"))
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

        agg_score = (
            0.55 * entry["best_score"]
            + 0.25 * mean_score
            + 0.20 * support_ratio
        )
        best_ppm = entry["best_signed_ppm"] if entry["best_abs_ppm"] < 9999.0 else 0.0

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

    pool = aggregated[:max_pool] if max_pool > 0 else aggregated
    for idx, cand in enumerate(pool, start=1):
        cand["candidate_rank"] = float(idx)
        cand["initial_rank"] = float(idx)

    return pool


def select_molecules_and_load_complete_spectra(
    parquet_path: Path,
    n_molecules: int,
    seed: int = 42,
    batch_size: int = 25_000,
    min_spectra_per_molecule: int = 1,
) -> pd.DataFrame:
    """
    Seleciona deterministicamente até `n_molecules` por `inchikey14` usando `seed`
    (opcionalmente priorizando moléculas com >= `min_spectra_per_molecule` espectros)
    e carrega TODOS os espectros pertencentes às moléculas selecionadas.
    """
    pf = pq.ParquetFile(parquet_path)
    schema_names = set(pf.schema_arrow.names)

    group_source = (
        "inchikey14"
        if "inchikey14" in schema_names
        else ("inchikey" if "inchikey" in schema_names else None)
    )
    if group_source is None:
        raise ValueError(
            f"Nenhuma coluna 'inchikey14' ou 'inchikey' encontrada em {parquet_path}. "
            f"Colunas disponíveis: {sorted(schema_names)}"
        )

    key_counts: dict[str, int] = {}
    for batch in pf.iter_batches(batch_size=batch_size, columns=[group_source]):
        vals = batch.to_pydict().get(group_source, [])
        for v in vals:
            s = _clean_str(v)
            if group_source == "inchikey" and len(s) >= 14:
                s = s[:14]
            if s:
                key_counts[s] = key_counts.get(s, 0) + 1

    cols = [c for c in _CANDIDATE_COLUMNS if c in schema_names]
    if not key_counts:
        return _normalize_schema_columns(pd.DataFrame(columns=cols))

    eligible_mols = sorted(
        k for k, cnt in key_counts.items() if cnt >= min_spectra_per_molecule
    )
    other_mols = sorted(
        k for k, cnt in key_counts.items() if cnt < min_spectra_per_molecule
    )
    del key_counts
    gc.collect()

    rng = np.random.default_rng(seed)
    perm_eligible = [str(m) for m in rng.permutation(eligible_mols)]
    perm_other = [str(m) for m in rng.permutation(other_mols)]
    ordered_pool = perm_eligible + perm_other

    if n_molecules > 0 and n_molecules < len(ordered_pool):
        selected_mols = set(ordered_pool[:n_molecules])
    else:
        selected_mols = set(ordered_pool)

    filtered_batches: list[pd.DataFrame] = []
    for batch in pf.iter_batches(batch_size=batch_size, columns=cols):
        sub_df = batch.to_pandas()
        if group_source == "inchikey14":
            grp_series = sub_df["inchikey14"].map(_clean_str)
        else:
            grp_series = sub_df["inchikey"].map(_clean_str).str[:14]

        mask = grp_series.isin(selected_mols)
        if mask.any():
            filtered_batches.append(sub_df.loc[mask].copy())
        del sub_df, grp_series

    if not filtered_batches:
        return _normalize_schema_columns(pd.DataFrame(columns=cols))

    out_df = pd.concat(filtered_batches, ignore_index=True)
    del filtered_batches
    gc.collect()
    return _normalize_schema_columns(out_df)


def partition_disjoint_splits(
    df: pd.DataFrame,
    val_fraction: float = 0.2,
    fit_fraction: float = 0.25,
    max_index_molecules: int = 0,
    max_fit_molecules: int = 0,
    max_val_molecules: int = 0,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    mol_ids = sorted(
        k for k in df["inchikey14"].map(_clean_str).unique().tolist() if k
    )
    if len(mol_ids) < 3:
        raise ValueError("São necessárias ao menos 3 moléculas distintas para splits disjuntos.")

    rng = np.random.default_rng(seed)
    shuffled = [str(m) for m in rng.permutation(mol_ids)]

    n_val = max(1, int(round(len(shuffled) * val_fraction)))
    if max_val_molecules > 0:
        n_val = min(n_val, max_val_molecules)
    n_val = min(n_val, len(shuffled) - 2)

    val_set = set(shuffled[:n_val])
    remaining = shuffled[n_val:]

    n_fit = max(1, int(round(len(remaining) * fit_fraction)))
    if max_fit_molecules > 0:
        n_fit = min(n_fit, max_fit_molecules)
    n_fit = min(n_fit, len(remaining) - 1)

    fit_set = set(remaining[:n_fit])
    idx_candidates = remaining[n_fit:]

    if max_index_molecules > 0 and max_index_molecules < len(idx_candidates):
        idx_set = set(idx_candidates[:max_index_molecules])
    else:
        idx_set = set(idx_candidates)

    key_series = df["inchikey14"].map(_clean_str)
    val_df = df[key_series.isin(val_set)].copy()
    fit_df = df[key_series.isin(fit_set)].copy()
    index_df = df[key_series.isin(idx_set)].copy()

    if len(index_df) == 0 or len(fit_df) == 0 or len(val_df) == 0:
        raise ValueError("Um dos splits disjuntos (index/fit/val) ficou vazio.")

    return index_df, fit_df, val_df


def partition_spectrum_splits(
    df: pd.DataFrame,
    val_fraction: float = 0.2,
    fit_fraction: float = 0.25,
    max_index_molecules: int = 0,
    max_fit_molecules: int = 0,
    max_val_molecules: int = 0,
    query_fraction_per_mol: float = 0.35,
    max_index_spectra_per_mol: int = 0,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Divide espectros dentro de moléculas multi-espectro (>= 2 espectros) para que:
    - O espectro exato de consulta NUNCA esteja no índice (zero vazamento de espectro);
    - A molécula-alvo (inchikey14) esteja representada no índice por outros espectros;
    - As moléculas de consulta de `fit_df` e `val_df` sejam disjuntas entre si.
    """
    work_df = df[df["inchikey14"].map(_clean_str) != ""].copy().reset_index(drop=True)
    counts = work_df["inchikey14"].value_counts()

    multi_mols = sorted(counts[counts >= 2].index.tolist())
    single_mols = sorted(counts[counts == 1].index.tolist())

    if len(multi_mols) < 2:
        raise ValueError(
            "O modo 'spectrum-split' exige ao menos 2 moléculas com >= 2 espectros na amostra."
        )

    rng = np.random.default_rng(seed)
    shuffled_multi = [str(m) for m in rng.permutation(multi_mols)]
    shuffled_single = [str(m) for m in rng.permutation(single_mols)]

    n_val = max(1, int(round(len(shuffled_multi) * val_fraction)))
    if max_val_molecules > 0:
        n_val = min(n_val, max_val_molecules)
    n_val = min(n_val, len(shuffled_multi) - 1)

    val_query_mols = set(shuffled_multi[:n_val])
    rem_multi = shuffled_multi[n_val:]

    n_fit = max(1, int(round(len(rem_multi) * fit_fraction)))
    if max_fit_molecules > 0:
        n_fit = min(n_fit, max_fit_molecules)
    n_fit = min(n_fit, len(rem_multi))

    fit_query_mols = set(rem_multi[:n_fit])
    bg_multi_mols = rem_multi[n_fit:]

    target_query_mols = val_query_mols | fit_query_mols
    bg_pool = bg_multi_mols + shuffled_single

    if max_index_molecules > 0:
        allowed_bg = max(0, max_index_molecules - len(target_query_mols))
        bg_selected = set(bg_pool[:allowed_bg])
    else:
        bg_selected = set(bg_pool)

    index_row_indices: list[int] = []
    fit_row_indices: list[int] = []
    val_row_indices: list[int] = []

    for mol_key, grp in work_df.groupby("inchikey14", sort=False):
        key = str(mol_key)
        row_ids = grp.index.to_numpy()

        if key in val_query_mols or key in fit_query_mols:
            perm_rows = rng.permutation(row_ids)
            n_q = max(1, int(round(len(perm_rows) * query_fraction_per_mol)))
            n_q = min(n_q, len(perm_rows) - 1)  # Garante ao menos 1 espectro no índice
            q_ids = perm_rows[:n_q].tolist()
            idx_ids = perm_rows[n_q:].tolist()
            if max_index_spectra_per_mol > 0:
                idx_ids = idx_ids[:max_index_spectra_per_mol]

            index_row_indices.extend(idx_ids)
            if key in val_query_mols:
                val_row_indices.extend(q_ids)
            else:
                fit_row_indices.extend(q_ids)
        elif key in bg_selected:
            r_ids = row_ids.tolist()
            if max_index_spectra_per_mol > 0:
                r_ids = r_ids[:max_index_spectra_per_mol]
            index_row_indices.extend(r_ids)

    index_df = work_df.loc[sorted(index_row_indices)].copy()
    fit_df = work_df.loc[sorted(fit_row_indices)].copy()
    val_df = work_df.loc[sorted(val_row_indices)].copy()

    if len(index_df) == 0 or len(fit_df) == 0 or len(val_df) == 0:
        raise ValueError("Um dos splits de spectrum-split (index/fit/val) ficou vazio.")

    return index_df, fit_df, val_df


def build_molecule_pools(
    index: RetrievalIndex,
    eval_df: pd.DataFrame,
    top_k_per_spectrum: int = 25,
    max_pool: int = 30,
    exclude_target_key: bool = False,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []

    for mol_key, mol_group in eval_df.groupby("inchikey14", sort=False):
        target_key = _clean_str(mol_key)
        excluded = target_key if (exclude_target_key and target_key) else None

        per_spectrum_hits: list[list[dict[str, Any]]] = []
        for row in mol_group.itertuples(index=False):
            pmz = getattr(row, "precursor_mz", None)
            try:
                pmz_val = float(pmz) if pmz is not None and np.isfinite(float(pmz)) else None
            except (TypeError, ValueError):
                pmz_val = None

            hits = index.search_spectrum(
                precursor_mz=pmz_val,
                adduct=_clean_str(getattr(row, "adduct", None)) or None,
                ionization_mode=_clean_str(getattr(row, "ionization_mode", None)) or None,
                ms2_mzs=getattr(row, "ms2_mzs", None),
                ms2_intensities=getattr(row, "ms2_normalized_intensities", None),
                top_k=top_k_per_spectrum,
                exclude_inchikey14=excluded,
            )
            per_spectrum_hits.append(hits)

        pool = aggregate_molecule_candidates(
            per_spectrum_hits,
            max_pool=max_pool,
        )

        records.append(
            {
                "molecule_id": target_key,
                "target_inchikey14": target_key,
                "n_spectra": int(len(mol_group)),
                "pool": pool,
            }
        )

    return records


def clone_pool(pool: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            **item,
            "source_scores": dict(item.get("source_scores") or {}),
            "source_ranks": dict(item.get("source_ranks") or {}),
        }
        for item in pool
    ]


def _is_ranker_fitted(ranker: CandidateRanker | None) -> bool:
    if ranker is None or not hasattr(ranker, "model"):
        return False
    return getattr(ranker.model, "classes_", None) is not None


def evaluate_variant(
    variant_name: str,
    records: list[dict[str, Any]],
    ranker: CandidateRanker | None,
    use_ml: bool,
    use_rrf: bool,
    use_rank1_gate: bool,
    baseline_metrics_by_mol: dict[str, dict[str, float]] | None = None,
) -> tuple[dict[str, Any], dict[str, dict[str, float]], list[dict[str, Any]]]:
    metrics_by_mol: dict[str, dict[str, float]] = {}
    per_mol_rows: list[dict[str, Any]] = []

    mrr25_scores: list[float] = []
    ndcg25_scores: list[float] = []
    rec25_scores: list[float] = []
    rec100_scores: list[float] = []
    rec500_scores: list[float] = []

    improved = 0
    worsened = 0
    unchanged = 0

    eval_top_k = max(25, 500)

    for rec in records:
        mol_id = rec["molecule_id"]
        target_key = rec["target_inchikey14"]
        pool_copy = clone_pool(rec["pool"])

        pool_copy.sort(
            key=lambda c: (
                -_get_val(c, "score", 0.0),
                _get_val(c, "candidate_rank", 9999.0),
                str(c.get("inchikey14", "")),
            )
        )
        for idx, c in enumerate(pool_copy, start=1):
            c["candidate_rank"] = float(idx)

        if use_ml or use_rrf:
            if ranker is None:
                ranker = CandidateRanker()
            if use_ml and len(pool_copy) > 0 and _is_ranker_fitted(ranker):
                X, _ = build_feature_matrix(pool_copy, enhanced=False)
                preds = ranker.predict(X)
                for c, p in zip(pool_copy, preds):
                    c["neural_score"] = float(p)
            else:
                for c in pool_copy:
                    c["neural_score"] = _get_val(c, "score", 0.0)

            ranked = ranker.rerank_candidates(
                pool_copy,
                X=None,
                use_rrf=use_rrf,
                use_rank1_gate=use_rank1_gate,
                top_k=max(eval_top_k, len(pool_copy)),
            )
        else:
            ranked = pool_copy[:eval_top_k]

        ranked_keys = [_clean_str(c.get("inchikey14")) for c in ranked]

        mrr25 = compute_mrr_at_k(ranked_keys, target_key, k=25)
        ndcg25 = compute_ndcg_at_k(ranked_keys, target_key, k=25)
        rec25 = compute_recall_at_k(ranked_keys, target_key, k=25)
        rec100 = compute_recall_at_k(ranked_keys, target_key, k=100)
        rec500 = compute_recall_at_k(ranked_keys, target_key, k=500)

        metrics_by_mol[mol_id] = {
            "mrr_at_25": mrr25,
            "ndcg_at_25": ndcg25,
            "recall_at_25": rec25,
            "recall_at_100": rec100,
            "recall_at_500": rec500,
        }

        mrr25_scores.append(mrr25)
        ndcg25_scores.append(ndcg25)
        rec25_scores.append(rec25)
        rec100_scores.append(rec100)
        rec500_scores.append(rec500)

        delta_mrr = 0.0
        delta_ndcg = 0.0
        if baseline_metrics_by_mol is not None:
            base_entry = baseline_metrics_by_mol.get(mol_id, {})
            base_mrr = base_entry.get("mrr_at_25", 0.0)
            base_ndcg = base_entry.get("ndcg_at_25", 0.0)
            delta_mrr = mrr25 - base_mrr
            delta_ndcg = ndcg25 - base_ndcg
            if delta_mrr > 1e-12:
                improved += 1
            elif delta_mrr < -1e-12:
                worsened += 1
            else:
                unchanged += 1

        per_mol_rows.append(
            {
                "variant": variant_name,
                "molecule_id": mol_id,
                "target_inchikey14": target_key,
                "n_spectra": rec["n_spectra"],
                "mrr_at_25": mrr25,
                "ndcg_at_25": ndcg25,
                "recall_at_25": rec25,
                "recall_at_100": rec100,
                "recall_at_500": rec500,
                "delta_mrr_vs_baseline": delta_mrr,
                "delta_ndcg_vs_baseline": delta_ndcg,
                "top1_inchikey14": ranked_keys[0] if ranked_keys else "",
            }
        )

    if 0 < len(records) < 5:
        print(f"\n[diagnostico] variant={variant_name}")
        for row in per_mol_rows:
            print(f"  TARGET: {row['target_inchikey14']} | TOP1: {row['top1_inchikey14']} | MRR@25: {row['mrr_at_25']:.4f}")

    mean_mrr25 = float(np.mean(mrr25_scores)) if mrr25_scores else 0.0
    mean_ndcg25 = float(np.mean(ndcg25_scores)) if ndcg25_scores else 0.0
    mean_rec25 = float(np.mean(rec25_scores)) if rec25_scores else 0.0
    mean_rec100 = float(np.mean(rec100_scores)) if rec100_scores else 0.0
    mean_rec500 = float(np.mean(rec500_scores)) if rec500_scores else 0.0
    hits500 = int(sum(1 for row in per_mol_rows if row["recall_at_500"] > 0.0))

    summary = {
        "variant": variant_name,
        "n_molecules": len(records),
        "mrr_at_25": mean_mrr25,
        "ndcg_at_25": mean_ndcg25,
        "recall_at_25": mean_rec25,
        "recall_at_100": mean_rec100,
        "recall_at_500": mean_rec500,
        "hits_at_500": hits500,
        "delta_mrr": 0.0,
        "delta_ndcg": 0.0,
        "improved_molecules": improved if baseline_metrics_by_mol is not None else 0,
        "worsened_molecules": worsened if baseline_metrics_by_mol is not None else 0,
        "unchanged_molecules": unchanged if baseline_metrics_by_mol is not None else len(records),
    }
    return summary, metrics_by_mol, per_mol_rows


def fit_ranker_from_records(
    fit_records: list[dict[str, Any]],
) -> CandidateRanker:
    """Treina CandidateRanker a partir dos pools de fit_df (sem vazar val_df)."""
    X_rows: list[np.ndarray] = []
    y_rows: list[int] = []

    for rec in fit_records:
        target_key = rec["target_inchikey14"]
        pool = rec["pool"]
        if not target_key or not pool:
            continue
        X_mol, _ = build_feature_matrix(pool, enhanced=False)
        y_mol = [
            1 if _clean_str(c.get("inchikey14")) == target_key else 0
            for c in pool
        ]
        if sum(y_mol) == 0:
            continue
        X_rows.append(X_mol)
        y_rows.extend(y_mol)

    ranker = CandidateRanker()
    if X_rows and len(set(y_rows)) > 1:
        X_all = np.vstack(X_rows)
        y_all = np.asarray(y_rows, dtype=np.int64)
        ranker.fit(X_all, y_all)

    return ranker


def main() -> None:
    parser = argparse.ArgumentParser(description="Ablation por inchikey14 (disjoint ou spectrum-split).")
    parser.add_argument("--parquet", type=Path, required=True, help="Caminho para o Parquet de espectros.")
    parser.add_argument("--output-dir", type=Path, default=Path("ablation_outputs"), help="Diretório de saída.")
    parser.add_argument(
        "--eval-mode",
        type=str,
        choices=("disjoint", "spectrum-split"),
        default="spectrum-split",
        help="Modo de avaliação: 'disjoint' (moléculas inéditas) ou 'spectrum-split' (espectros separados por molécula).",
    )
    parser.add_argument("--val-fraction", type=float, default=0.2, help="Fração de moléculas para validação.")
    parser.add_argument("--fit-fraction", type=float, default=0.25, help="Fração restante usada para ajuste do ranker.")
    parser.add_argument("--query-fraction", type=float, default=0.35, help="Fração de espectros por molécula usados como consulta em spectrum-split.")
    parser.add_argument("--seed", type=int, default=42, help="Seed aleatória.")
    parser.add_argument("--max-total-molecules", type=int, default=600, help="Total de moléculas sorteadas com seed (0 = todas).")
    parser.add_argument("--max-index-molecules", type=int, default=450, help="Limite de moléculas no índice (0 = todas restantes).")
    parser.add_argument("--max-fit-molecules", type=int, default=100, help="Limite de moléculas para ajustar ranker (0 = todas).")
    parser.add_argument("--max-val-molecules", type=int, default=80, help="Limite de moléculas de validação (0 = todas).")
    parser.add_argument("--top-k-spectrum", type=int, default=25, help="Top-K por espectro.")
    parser.add_argument("--max-pool", type=int, default=30, help="Tamanho máximo do pool por molécula.")
    parser.add_argument(
        "--max-index-spectra-per-mol",
        type=int,
        default=0,
        help="Limite de espectros por molécula no índice em spectrum-split (0 = sem limite).",
    )
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    min_specs = 2 if args.eval_mode == "spectrum-split" else 1
    selected_df = select_molecules_and_load_complete_spectra(
        parquet_path=args.parquet,
        n_molecules=args.max_total_molecules,
        seed=args.seed,
        min_spectra_per_molecule=min_specs,
    )
    print(
        f"[sample] eval_mode={args.eval_mode} | linhas_completas={len(selected_df)} | "
        f"moleculas_selecionadas={selected_df['inchikey14'].nunique() if len(selected_df) else 0}"
    )

    if args.eval_mode == "spectrum-split":
        index_df, fit_df, val_df = partition_spectrum_splits(
            df=selected_df,
            val_fraction=args.val_fraction,
            fit_fraction=args.fit_fraction,
            max_index_molecules=args.max_index_molecules,
            max_fit_molecules=args.max_fit_molecules,
            max_val_molecules=args.max_val_molecules,
            query_fraction_per_mol=args.query_fraction,
            max_index_spectra_per_mol=args.max_index_spectra_per_mol,
            seed=args.seed,
        )
    else:
        index_df, fit_df, val_df = partition_disjoint_splits(
            df=selected_df,
            val_fraction=args.val_fraction,
            fit_fraction=args.fit_fraction,
            max_index_molecules=args.max_index_molecules,
            max_fit_molecules=args.max_fit_molecules,
            max_val_molecules=args.max_val_molecules,
            seed=args.seed,
        )

    del selected_df
    gc.collect()

    print(
        f"[splits] index_rows={len(index_df)} ({index_df['inchikey14'].nunique()} mols) | "
        f"fit_rows={len(fit_df)} ({fit_df['inchikey14'].nunique()} mols) | "
        f"val_rows={len(val_df)} ({val_df['inchikey14'].nunique()} mols)"
    )

    with tempfile.TemporaryDirectory(prefix="casmi_ablation_idx_") as tmp_dir:
        temp_index_parquet = Path(tmp_dir) / "index_split.parquet"
        index_df.to_parquet(temp_index_parquet, index=False)
        del index_df
        gc.collect()

        index = RetrievalIndex.build_from_train_parquet(temp_index_parquet)
        temp_index_parquet.unlink(missing_ok=True)

        fit_records = build_molecule_pools(
            index=index,
            eval_df=fit_df,
            top_k_per_spectrum=args.top_k_spectrum,
            max_pool=args.max_pool,
            exclude_target_key=False,
        )
        del fit_df
        gc.collect()

        fitted_ranker = fit_ranker_from_records(fit_records)
        print(f"[ranker] modelo_ajustado={_is_ranker_fitted(fitted_ranker)}")
        del fit_records
        gc.collect()

        val_records = build_molecule_pools(
            index=index,
            eval_df=val_df,
            top_k_per_spectrum=args.top_k_spectrum,
            max_pool=args.max_pool,
            exclude_target_key=False,
        )
        del val_df, index
        gc.collect()

    configs = [
        ("01_baseline_agg", None, False, False, False),
        ("02_rrf_only", fitted_ranker, False, True, False),
        ("03_rrf_plus_gate", fitted_ranker, False, True, True),
        ("04_ml_only", fitted_ranker, True, False, False),
        ("05_ml_plus_rrf_plus_gate", fitted_ranker, True, True, True),
    ]

    summaries: list[dict[str, Any]] = []
    all_mol_rows: list[dict[str, Any]] = []
    baseline_metrics: dict[str, dict[str, float]] | None = None
    baseline_mean_mrr = 0.0
    baseline_mean_ndcg = 0.0

    for name, rnk, use_ml, use_rrf, use_gate in configs:
        summary, mol_metrics_map, mol_rows = evaluate_variant(
            variant_name=name,
            records=val_records,
            ranker=rnk,
            use_ml=use_ml,
            use_rrf=use_rrf,
            use_rank1_gate=use_gate,
            baseline_metrics_by_mol=baseline_metrics,
        )
        if baseline_metrics is None:
            baseline_metrics = mol_metrics_map
            baseline_mean_mrr = summary["mrr_at_25"]
            baseline_mean_ndcg = summary["ndcg_at_25"]
            summary["unchanged_molecules"] = len(val_records)

        summary["delta_mrr"] = summary["mrr_at_25"] - baseline_mean_mrr
        summary["delta_ndcg"] = summary["ndcg_at_25"] - baseline_mean_ndcg

        summaries.append(summary)
        all_mol_rows.extend(mol_rows)

    summary_df = pd.DataFrame(summaries)
    mol_df = pd.DataFrame(all_mol_rows)

    summary_csv = args.output_dir / "ablation_summary.csv"
    mol_csv = args.output_dir / "ablation_per_molecule.csv"
    summary_json = args.output_dir / "ablation_summary.json"

    summary_df.to_csv(summary_csv, index=False)
    mol_df.to_csv(mol_csv, index=False)
    summary_json.write_text(json.dumps(summaries, indent=2), encoding="utf-8")

    print(summary_df.to_string(index=False))
    print(f"\nSalvos em: {summary_csv} e {mol_csv}")


if __name__ == "__main__":
    main()