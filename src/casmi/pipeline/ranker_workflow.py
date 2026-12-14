from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from casmi.baseline_pipeline import compute_spectrum_weight, spectrum_to_feature_vector
from casmi.candidate_features import build_candidate_features
from casmi.metrics import mrr_at_k
from casmi.models.ranker import CandidateRanker
from casmi.pipeline.candidates import Candidate, merge_candidates, reciprocal_rank_fusion
from casmi.retrieval_index import RetrievalIndex

RANKER_FEATURE_NAMES: list[str] = [
    "mass_error_ppm",
    "mass_score",
    "cosine_score",
    "spectral_entropy",
    "support_count",
    "support_ratio",
    "query_spectra",
    "candidate_rank",
]


def _spectrum_entropy(mzs: Any, intensities: Any) -> float:
    if mzs is None or intensities is None:
        return 0.0
    arr = np.asarray(intensities, dtype=np.float64).ravel()
    arr = arr[np.isfinite(arr) & (arr > 0.0)]
    if arr.size <= 1:
        return 0.0
    probs = arr / float(np.sum(arr))
    probs = probs[probs > 0.0]
    if probs.size <= 1:
        return 0.0
    ent = -float(np.sum(probs * np.log(probs))) / math.log(float(probs.size))
    return float(max(0.0, min(1.0, ent)))


def build_molecule_candidates(
    mol_df: pd.DataFrame,
    index: RetrievalIndex,
    *,
    key_to_smiles: dict[str, str] | None = None,
    hits_per_spectrum: int = 40,
    max_candidates: int = 100,
    rrf_weights: dict[str, float] | None = None,
    rrf_constant: int = 60,
) -> list[Candidate]:
    """Agrega múltiplos espectros de uma molécula em lista deduplicada e ranqueada de Candidate."""
    if max_candidates <= 0:
        raise ValueError("max_candidates deve ser positivo.")
    if hits_per_spectrum <= 0:
        raise ValueError("hits_per_spectrum deve ser positivo.")

    n_spectra = len(mol_df)
    if n_spectra == 0:
        return []

    weights_by_source: dict[str, float] = dict(rrf_weights) if rrf_weights else {
        "retrieval": 1.0,
        "cosine": 0.8,
    }
    per_key_best_hit: dict[str, dict[str, Any]] = {}
    per_key_w_sum: dict[str, float] = {}
    per_key_w_total: dict[str, float] = {}
    per_key_hits: dict[str, int] = {}
    per_key_entropy_sum: dict[str, float] = {}

    for row in mol_df.itertuples(index=False):
        mzs = getattr(row, "ms2_mzs", None)
        ints = getattr(row, "ms2_normalized_intensities", None)
        pmz = getattr(row, "precursor_mz", None)
        bpi = getattr(row, "base_peak_intensity", None)
        adduct = getattr(row, "adduct", None)
        ion_mode = getattr(row, "ionization_mode", None)

        spec_w = compute_spectrum_weight(mzs, ints, precursor_mz=pmz, base_peak_intensity=bpi)
        ent = _spectrum_entropy(mzs, ints)

        hits = index.search_spectrum(
            precursor_mz=pmz,
            adduct=adduct,
            ionization_mode=ion_mode,
            ms2_mzs=mzs,
            ms2_intensities=ints,
            top_k=hits_per_spectrum,
        )

        seen_in_this_spec: set[str] = set()
        for hit in hits:
            key14 = str(hit.get("inchikey14", "")).strip()
            if not key14:
                continue

            raw_sc = hit.get("score", 0.0)
            sc = float(raw_sc) if raw_sc is not None and math.isfinite(float(raw_sc)) else 0.0

            per_key_w_sum[key14] = per_key_w_sum.get(key14, 0.0) + sc * spec_w
            per_key_w_total[key14] = per_key_w_total.get(key14, 0.0) + spec_w
            per_key_entropy_sum[key14] = per_key_entropy_sum.get(key14, 0.0) + ent

            if key14 not in seen_in_this_spec:
                seen_in_this_spec.add(key14)
                per_key_hits[key14] = per_key_hits.get(key14, 0) + 1

            prev = per_key_best_hit.get(key14)
            if prev is None or sc > float(prev.get("score", -1.0)):
                per_key_best_hit[key14] = hit

    ranked_keys = sorted(
        per_key_best_hit.keys(),
        key=lambda k: (
            -(per_key_w_sum[k] / per_key_w_total[k] if per_key_w_total.get(k, 0.0) > 0.0 else 0.0),
            k,
        ),
    )[:max_candidates]

    retrieval_group: list[Candidate] = []
    cosine_group: list[Candidate] = []

    by_cosine = sorted(
        ranked_keys,
        key=lambda k: (-float(per_key_best_hit[k].get("cosine_score", 0.0)), k),
    )
    cosine_rank_map = {k: idx + 1 for idx, k in enumerate(by_cosine)}

    for rank_idx, key14 in enumerate(ranked_keys, start=1):
        best = per_key_best_hit[key14]
        hits_cnt = float(per_key_hits.get(key14, 0))
        w_mean = (
            per_key_w_sum[key14] / per_key_w_total[key14]
            if per_key_w_total.get(key14, 0.0) > 0.0
            else 0.0
        )
        support_ratio = hits_cnt / float(n_spectra)
        mean_ent = per_key_entropy_sum.get(key14, 0.0) / max(hits_cnt, 1.0)
        smi = (key_to_smiles.get(key14) if key_to_smiles else None) or str(best.get("smiles", ""))

        feat_dict = {
            "mass_error_ppm": float(best.get("mass_error_ppm", 0.0)),
            "mass_score": float(best.get("mass_score", 0.0)),
            "cosine_score": float(best.get("cosine_score", 0.0)),
            "spectral_entropy": mean_ent,
            "support_count": hits_cnt,
            "support_ratio": support_ratio,
            "query_spectra": float(n_spectra),
            "initial_rank": float(rank_idx),
        }

        retrieval_group.append(
            Candidate(
                smiles=smi,
                inchikey14=key14,
                exact_mass=float(best.get("exact_mass", 0.0)),
                source_scores={"retrieval": w_mean},
                source_ranks={"retrieval": rank_idx},
                features=dict(feat_dict),
            )
        )
        cosine_group.append(
            Candidate(
                smiles=smi,
                inchikey14=key14,
                exact_mass=float(best.get("exact_mass", 0.0)),
                source_scores={"cosine": float(best.get("cosine_score", 0.0))},
                source_ranks={"cosine": cosine_rank_map[key14]},
                features=dict(feat_dict),
            )
        )

    merged = merge_candidates([retrieval_group, cosine_group])
    return reciprocal_rank_fusion(merged, weights=weights_by_source, constant=rrf_constant)


def build_training_table(
    grouped_spectra: list[tuple[str, str, pd.DataFrame]],
    index: RetrievalIndex,
    *,
    key_to_smiles: dict[str, str] | None = None,
    max_candidates: int = 100,
) -> pd.DataFrame:
    """Monta tabela de features (query_id, inchikey14, features..., is_correct) sem vazamento."""
    records: list[dict[str, Any]] = []
    for mol_id, target_key14, mol_df in grouped_spectra:
        cands = build_molecule_candidates(
            mol_df,
            index,
            key_to_smiles=key_to_smiles,
            max_candidates=max_candidates,
        )
        for cand in cands:
            feats = build_candidate_features(cand)
            records.append(
                {
                    "query_id": str(mol_id),
                    "inchikey14": cand.inchikey14,
                    "smiles": cand.smiles,
                    "rrf_score": float(cand.final_score),
                    **feats,
                    "is_correct": int(cand.inchikey14 == str(target_key14)),
                }
            )

    if not records:
        return pd.DataFrame(
            columns=["query_id", "inchikey14", "smiles", "rrf_score", *RANKER_FEATURE_NAMES, "is_correct"]
        )
    return pd.DataFrame(records)


def train_and_evaluate_ranker(
    train_spectra_df: pd.DataFrame,
    val_spectra_df: pd.DataFrame,
    ref_df: pd.DataFrame,
    *,
    max_candidates: int = 100,
    top_k: int = 25,
    random_state: int = 42,
) -> dict[str, Any]:
    """Treina RetrievalIndex + CandidateRanker em treino e avalia MRR@25 (RRF vs Ranker) na validação."""
    if top_k <= 0:
        raise ValueError("top_k deve ser positivo.")

    key_to_smiles = dict(
        zip(ref_df["inchikey14"].astype(str), ref_df["smiles"].astype(str))
    )
    key_to_mass = dict(
        zip(
            ref_df["inchikey14"].astype(str),
            pd.to_numeric(ref_df["exact_mass"], errors="coerce").fillna(0.0),
        )
    )

    train_vecs = [
        spectrum_to_feature_vector(
            getattr(r, "ms2_mzs", None),
            getattr(r, "ms2_normalized_intensities", None),
            precursor_mz=getattr(r, "precursor_mz", None),
        )
        for r in train_spectra_df.itertuples(index=False)
    ]
    vec_matrix = np.vstack(train_vecs).astype(np.float32) if train_vecs else np.empty((0, 0), dtype=np.float32)
    meta_df = pd.DataFrame(
        {
            "inchikey14": train_spectra_df["inchikey14"].astype(str).tolist(),
            "normalized_smiles": [
                key_to_smiles.get(str(k), "") for k in train_spectra_df["inchikey14"].astype(str)
            ],
            "exact_mass": [
                key_to_mass.get(str(k), 0.0) for k in train_spectra_df["inchikey14"].astype(str)
            ],
            "precursor_mz": (
                train_spectra_df["precursor_mz"].tolist()
                if "precursor_mz" in train_spectra_df.columns
                else [np.nan] * len(train_spectra_df)
            ),
            "adduct": (
                train_spectra_df["adduct"].tolist()
                if "adduct" in train_spectra_df.columns
                else [""] * len(train_spectra_df)
            ),
        }
    )
    index = RetrievalIndex(vec_matrix, meta_df)

    train_groups: list[tuple[str, str, pd.DataFrame]] = []
    for mol_id, grp in train_spectra_df.groupby("molecule_id", sort=False):
        target_k = str(grp["inchikey14"].iloc[0])
        train_groups.append((str(mol_id), target_k, grp))

    val_groups: list[tuple[str, str, pd.DataFrame]] = []
    targets_by_mol: dict[str, str] = {}
    for mol_id, grp in val_spectra_df.groupby("molecule_id", sort=False):
        mid = str(mol_id)
        target_k = str(grp["inchikey14"].iloc[0])
        targets_by_mol[mid] = target_k
        val_groups.append((mid, target_k, grp))

    train_feat_df = build_training_table(
        train_groups, index, key_to_smiles=key_to_smiles, max_candidates=max_candidates
    )
    val_feat_df = build_training_table(
        val_groups, index, key_to_smiles=key_to_smiles, max_candidates=max_candidates
    )

    rrf_preds: dict[str, list[str]] = {}
    for mid, grp in val_feat_df.groupby("query_id", sort=False):
        ordered = grp.sort_values(["rrf_score", "inchikey14"], ascending=[False, True], kind="mergesort")
        rrf_preds[str(mid)] = ordered["inchikey14"].drop_duplicates().head(top_k).tolist()
    mrr_before = float(mrr_at_k(rrf_preds, targets_by_mol, k=top_k))

    ranker: CandidateRanker | None = None
    mrr_after = mrr_before
    if (
        not train_feat_df.empty
        and train_feat_df["is_correct"].nunique() >= 2
        and not val_feat_df.empty
    ):
        ranker = CandidateRanker.create(RANKER_FEATURE_NAMES, random_state=random_state)
        ranker.fit(train_feat_df, target_column="is_correct")

        val_scored = val_feat_df.copy()
        val_scored["ranker_score"] = ranker.predict_scores(val_scored)
        val_scored["final_rank_score"] = (
            0.75 * val_scored["ranker_score"] + 0.25 * val_scored["rrf_score"]
        )

        ranker_preds: dict[str, list[str]] = {}
        for mid, grp in val_scored.groupby("query_id", sort=False):
            ordered = grp.sort_values(
                ["final_rank_score", "inchikey14"], ascending=[False, True], kind="mergesort"
            )
            ranker_preds[str(mid)] = ordered["inchikey14"].drop_duplicates().head(top_k).tolist()
        mrr_after = float(mrr_at_k(ranker_preds, targets_by_mol, k=top_k))

    return {
        "index": index,
        "ranker": ranker,
        "val_molecules": len(targets_by_mol),
        "mrr_at_25_rrf": mrr_before,
        "mrr_at_25_ranker": mrr_after,
    }


def generate_submission_with_ranker(
    test_df: pd.DataFrame,
    index: RetrievalIndex,
    ref_df: pd.DataFrame,
    *,
    ranker: CandidateRanker | None = None,
    sample_submission_df: pd.DataFrame | None = None,
    output_csv: str | Path = "submission.csv",
    max_candidates: int = 100,
    top_k: int = 25,
) -> pd.DataFrame:
    """Gera e salva submission.csv (molecule_id,smiles) usando RetrievalIndex + CandidateRanker."""
    if top_k <= 0:
        raise ValueError("top_k deve ser positivo.")

    key_to_smiles = dict(
        zip(ref_df["inchikey14"].astype(str), ref_df["smiles"].astype(str))
    )
    fallback_smiles: list[str] = []
    seen_fb: set[str] = set()
    for smi in ref_df["smiles"].astype(str):
        cleaned_smi = smi.strip()
        if cleaned_smi and cleaned_smi not in seen_fb:
            seen_fb.add(cleaned_smi)
            fallback_smiles.append(cleaned_smi)
        if len(fallback_smiles) >= top_k * 2:
            break

    mol_items: list[tuple[str, pd.DataFrame]] = [
        (str(mol_id), grp) for mol_id, grp in test_df.groupby("molecule_id", sort=False)
    ]

    all_rows: list[dict[str, Any]] = []
    for mid, grp in mol_items:
        cands = build_molecule_candidates(
            grp, index, key_to_smiles=key_to_smiles, max_candidates=max_candidates
        )
        for cand in cands:
            feats = build_candidate_features(cand)
            all_rows.append(
                {
                    "query_id": mid,
                    "inchikey14": cand.inchikey14,
                    "smiles": cand.smiles or key_to_smiles.get(cand.inchikey14, ""),
                    "rrf_score": float(cand.final_score),
                    **feats,
                }
            )

    grouped_preds: dict[str, pd.DataFrame] = {}
    if all_rows:
        feat_df = pd.DataFrame(all_rows)
        if ranker is not None and ranker.is_fitted():
            feat_df["ranker_score"] = ranker.predict_scores(feat_df)
            feat_df["sort_score"] = 0.75 * feat_df["ranker_score"] + 0.25 * feat_df["rrf_score"]
        else:
            feat_df["sort_score"] = feat_df["rrf_score"]

        for mid, grp in feat_df.groupby("query_id", sort=False):
            grouped_preds[str(mid)] = grp.sort_values(
                ["sort_score", "inchikey14"], ascending=[False, True], kind="mergesort"
            )

    if sample_submission_df is not None and "molecule_id" in sample_submission_df.columns:
        ordered_ids = [str(x) for x in sample_submission_df["molecule_id"].tolist()]
    else:
        ordered_ids = [mid for mid, _ in mol_items]

    sub_rows: list[dict[str, str]] = []
    for mid in ordered_ids:
        chosen: list[str] = []
        seen_smi: set[str] = set()
        seen_keys: set[str] = set()

        grp_df = grouped_preds.get(mid)
        if grp_df is not None:
            for r in grp_df.itertuples(index=False):
                k14 = str(getattr(r, "inchikey14", "")).strip()
                smi = str(getattr(r, "smiles", "")).strip() or key_to_smiles.get(k14, "")
                if not smi or smi in seen_smi:
                    continue
                if k14 and k14 in seen_keys:
                    continue
                seen_smi.add(smi)
                if k14:
                    seen_keys.add(k14)
                chosen.append(smi)
                if len(chosen) >= top_k:
                    break

        for fb in fallback_smiles:
            if len(chosen) >= top_k:
                break
            if fb not in seen_smi:
                seen_smi.add(fb)
                chosen.append(fb)

        sub_rows.append({"molecule_id": mid, "smiles": ";".join(chosen[:top_k])})

    sub_df = pd.DataFrame(sub_rows, columns=["molecule_id", "smiles"])
    out_path = Path(output_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sub_df.to_csv(out_path, index=False)
    return sub_df