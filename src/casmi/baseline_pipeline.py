"""Pipeline baseline para Enveda CASMI 2026 (MRR@25 e submission.csv).

Os perfis espectrais são armazenados em formato esparso (índices + valores),
sem alocar um vetor denso de 8.000 posições para cada molécula.
"""
from __future__ import annotations

import heapq
import logging
import math
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.model_selection import GroupShuffleSplit

from casmi.adducts import mass_error_ppm, ppm_mass_window, precursor_mz_to_neutral_mass
from casmi.molecules_ref import (
    DEFAULT_OUTPUT_PATH as DEFAULT_REF_PATH,
    build_molecules_ref,
    canonicalize_tautomer_and_key14,
    load_molecules_ref,
)

LOGGER = logging.getLogger("casmi.baseline_pipeline")
TOP_K = 25
MAX_SUBMISSION_CANDIDATES = 25
DEFAULT_RERANK_POOL = 64
DEFAULT_MZ_TOLERANCE = 0.02
MZ_BIN_WIDTH = 0.25
MAX_MZ_BIN = 1500.0
NUM_MZ_BINS = int(MAX_MZ_BIN / MZ_BIN_WIDTH)
NEUTRAL_LOSS_BIN_WIDTH = 0.25
MAX_NL_BIN = 500.0
NUM_NL_BINS = int(MAX_NL_BIN / NEUTRAL_LOSS_BIN_WIDTH)
FEATURE_DIM = NUM_MZ_BINS + NUM_NL_BINS
DEFAULT_PARQUET_BATCH_SIZE = 100_000


def _validate_non_negative_int(value: Any, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} deve ser um inteiro não negativo.")
    result = int(value)
    if result < 0:
        raise ValueError(f"{name} deve ser um inteiro não negativo.")
    return result


def _finite_non_negative(value: Any, name: str) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} deve ser finito e não negativo.")
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} deve ser finito e não negativo.") from exc
    if not math.isfinite(result) or result < 0:
        raise ValueError(f"{name} deve ser finito e não negativo.")
    return result


def _fallback_tolerant_cosine(
    query_mzs: np.ndarray, query_ints: np.ndarray,
    ref_mzs: np.ndarray, ref_ints: np.ndarray,
    tolerance: float = DEFAULT_MZ_TOLERANCE,
) -> float:
    """Cosseno com pareamento guloso um-a-um dentro da tolerância absoluta."""
    tolerance = _finite_non_negative(tolerance, "tolerance")
    if (query_mzs.size == 0 or query_ints.size == 0 or
            ref_mzs.size == 0 or ref_ints.size == 0):
        return 0.0
    if query_mzs.size != query_ints.size or ref_mzs.size != ref_ints.size:
        return 0.0
    qw = np.sqrt(np.clip(query_ints, 0.0, None))
    rw = np.sqrt(np.clip(ref_ints, 0.0, None))
    qnorm, rnorm = float(np.linalg.norm(qw)), float(np.linalg.norm(rw))
    if qnorm <= 0 or rnorm <= 0:
        return 0.0
    pairs: list[tuple[float, int, int]] = []
    for qi, qm in enumerate(query_mzs):
        for ri in np.flatnonzero(np.abs(ref_mzs - qm) <= tolerance):
            product = float(qw[qi] * rw[ri])
            if product > 0:
                pairs.append((product, qi, int(ri)))
    pairs.sort(key=lambda item: (-item[0], item[1], item[2]))
    used_q: set[int] = set()
    used_r: set[int] = set()
    dot = 0.0
    for product, qi, ri in pairs:
        if qi not in used_q and ri not in used_r:
            used_q.add(qi)
            used_r.add(ri)
            dot += product
    return float(np.clip(dot / (qnorm * rnorm), 0.0, 1.0))


def _resolve_tolerant_cosine_fn() -> Callable[[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float], float]:
    try:
        from casmi import spectra as spectra_module  # type: ignore[import-not-found]
    except ImportError:
        return _fallback_tolerant_cosine
    fn = getattr(spectra_module, "cosine_similarity_tolerance", None)
    if not callable(fn):
        return _fallback_tolerant_cosine

    def wrapped(qm: np.ndarray, qi: np.ndarray, rm: np.ndarray, ri: np.ndarray, tol: float) -> float:
        try:
            value = fn(qm, qi, rm, ri, tol)
        except TypeError:
            try:
                value = fn(qm, qi, rm, ri, tolerance=tol)
            except TypeError:
                return _fallback_tolerant_cosine(qm, qi, rm, ri, tol)
        try:
            score = float(value)
        except (TypeError, ValueError, OverflowError):
            return 0.0
        return float(np.clip(score, 0.0, 1.0)) if math.isfinite(score) else 0.0
    return wrapped


_TOLERANT_COSINE_FN = _resolve_tolerant_cosine_fn()


def compute_mrr_at_k(
    predictions_by_mol: dict[str, list[str]], ground_truth_by_mol: dict[str, str], k: int = TOP_K,
) -> float:
    """Calcula MRR@k. Cada chave de ground truth representa uma consulta/molécula."""
    if isinstance(k, (bool, np.bool_)) or not isinstance(k, (int, np.integer)) or int(k) <= 0:
        raise ValueError("k deve ser um inteiro positivo.")
    if not ground_truth_by_mol:
        return 0.0
    total = 0.0
    for mol_id, target in ground_truth_by_mol.items():
        if target is None or not str(target).strip():
            continue
        for rank, candidate in enumerate(predictions_by_mol.get(mol_id, [])[:int(k)], start=1):
            if candidate == target:
                total += 1.0 / rank
                break
    return float(total / len(ground_truth_by_mol))


def deduplicate_candidates_by_key14(
    candidates: Iterable[tuple[str, str, float]], *, max_candidates: int = TOP_K,
) -> list[tuple[str, str, float]]:
    """Canonicaliza e deduplica candidatos por InChIKey14, preservando a ordem."""
    limit = _validate_non_negative_int(max_candidates, "max_candidates")
    if limit == 0:
        return []
    seen: set[str] = set()
    result: list[tuple[str, str, float]] = []
    for smi, raw_key, raw_score in candidates:
        if not isinstance(smi, str) or not smi.strip():
            continue
        canonical_smi, canonical_key, _, _ = canonicalize_tautomer_and_key14(smi)
        key = canonical_key or (raw_key.strip() if isinstance(raw_key, str) else "")
        final_smi = canonical_smi or smi.strip()
        if not key or key in seen:
            continue
        try:
            score = float(raw_score)
        except (TypeError, ValueError, OverflowError):
            score = 0.0
        if not math.isfinite(score):
            score = 0.0
        seen.add(key)
        result.append((final_smi, key, score))
        if len(result) >= limit:
            break
    return result


def _clean_peaks(
    mzs: Any, intensities: Any, precursor_mz: float | None = None, *,
    rel_floor: float = 0.005, max_peaks: int = 128,
) -> tuple[np.ndarray, np.ndarray]:
    """Remove picos inválidos/ruído e retorna no máximo max_peaks picos por intensidade."""
    max_peaks = _validate_non_negative_int(max_peaks, "max_peaks")
    rel_floor = _finite_non_negative(rel_floor, "rel_floor")
    empty = (np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64))
    if max_peaks == 0 or mzs is None or intensities is None:
        return empty
    try:
        mz = np.asarray(mzs, dtype=np.float64).ravel()
        intensity = np.asarray(intensities, dtype=np.float64).ravel()
    except (TypeError, ValueError, OverflowError):
        return empty
    if mz.size == 0 or mz.size != intensity.size:
        return empty
    valid = np.isfinite(mz) & np.isfinite(intensity) & (mz > 0) & (intensity > 0)
    if precursor_mz is not None and not isinstance(precursor_mz, (bool, np.bool_)):
        try:
            pmz = float(precursor_mz)
            if math.isfinite(pmz) and pmz > 0:
                valid &= mz <= pmz + 2.0
        except (TypeError, ValueError, OverflowError):
            pass
    if not valid.any():
        return empty
    mz, intensity = mz[valid], intensity[valid]
    rel = intensity / float(intensity.max())
    keep = rel >= rel_floor
    if keep.any():
        mz, rel = mz[keep], rel[keep]
    else:
        best = int(np.argmax(rel))
        mz, rel = mz[[best]], rel[[best]]
    if mz.size > max_peaks:
        chosen = np.argsort(-rel, kind="stable")[:max_peaks]
        mz, rel = mz[chosen], rel[chosen]
    order = np.argsort(mz, kind="stable")
    return mz[order], rel[order]


def compute_spectrum_weight(
    mzs: Any, intensities: Any, precursor_mz: float | None = None,
    base_peak_intensity: float | None = None,
) -> float:
    mz, rel = _clean_peaks(mzs, intensities, precursor_mz)
    n = int(mz.size)
    if n == 0:
        return 0.1
    peak_factor = min(1.0, math.log1p(n) / math.log1p(25.0))
    entropy_factor = 0.5
    total = float(rel.sum())
    if total > 0:
        p = rel / total
        p = p[p > 0]
        if p.size > 1:
            entropy = -float(np.sum(p * np.log(p))) / math.log(float(p.size))
            if math.isfinite(entropy):
                entropy_factor = float(np.clip(entropy, 0.25, 1.0))
    bpi_factor = 1.0
    if base_peak_intensity is not None and not isinstance(base_peak_intensity, (bool, np.bool_)):
        try:
            bpi = float(base_peak_intensity)
            if math.isfinite(bpi) and bpi > 0:
                bpi_factor = float(np.clip(math.log10(max(bpi, 10.0)) / 3.0, 0.5, 1.5))
        except (TypeError, ValueError, OverflowError):
            pass
    return float(max(0.15, 0.5 * peak_factor + 0.3 * entropy_factor + 0.2 * bpi_factor))


def _spectrum_sparse_components(
    mzs: Any, intensities: Any, precursor_mz: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Retorna índices e valores não nulos do vetor espectral normalizado."""
    mz, rel = _clean_peaks(mzs, intensities, precursor_mz)
    if mz.size == 0:
        return np.empty(0, np.int32), np.empty(0, np.float32)
    weights = np.sqrt(np.clip(rel, 0.0, None)).astype(np.float32)
    indices: list[np.ndarray] = []
    values: list[np.ndarray] = []
    in_mz = (mz > 0) & (mz < MAX_MZ_BIN)
    if in_mz.any():
        bins = np.clip((mz[in_mz] / MZ_BIN_WIDTH).astype(np.int32), 0, NUM_MZ_BINS - 1)
        unique, inverse = np.unique(bins, return_inverse=True)
        indices.append(unique)
        values.append(np.bincount(inverse, weights=weights[in_mz]).astype(np.float32))
    if precursor_mz is not None and not isinstance(precursor_mz, (bool, np.bool_)):
        try:
            pmz = float(precursor_mz)
        except (TypeError, ValueError, OverflowError):
            pmz = math.nan
        if math.isfinite(pmz) and pmz > 0:
            nl = pmz - mz
            mask = (nl > 0.5) & (nl < MAX_NL_BIN)
            if mask.any():
                bins = np.clip((nl[mask] / NEUTRAL_LOSS_BIN_WIDTH).astype(np.int32), 0, NUM_NL_BINS - 1) + NUM_MZ_BINS
                unique, inverse = np.unique(bins, return_inverse=True)
                indices.append(unique)
                values.append((np.bincount(inverse, weights=weights[mask]) * 0.75).astype(np.float32))
    if not indices:
        return np.empty(0, np.int32), np.empty(0, np.float32)
    idx = np.concatenate(indices)
    val = np.concatenate(values)
    unique, inverse = np.unique(idx, return_inverse=True)
    summed = np.bincount(inverse, weights=val).astype(np.float32)
    norm = float(np.linalg.norm(summed))
    if norm > 0 and math.isfinite(norm):
        summed /= norm
    keep = summed != 0
    return unique[keep].astype(np.int32), summed[keep].astype(np.float32)


def spectrum_to_feature_vector(
    mzs: Any, intensities: Any, precursor_mz: float | None = None,
) -> np.ndarray:
    """API compatível: retorna vetor denso normalizado (uso pontual/consulta)."""
    indices, values = _spectrum_sparse_components(mzs, intensities, precursor_mz)
    vector = np.zeros(FEATURE_DIM, dtype=np.float32)
    if indices.size:
        vector[indices] = values
    return vector


@dataclass(frozen=True)
class SparseProfile:
    """Perfil unitário esparso: posições e valores não nulos do vetor de features."""
    indices: np.ndarray
    values: np.ndarray

    def dot(self, dense_vector: np.ndarray) -> float:
        if self.indices.size == 0:
            return 0.0
        return float(np.dot(dense_vector[self.indices], self.values))


class _IndexAccumulator:
    """Acumulador incremental; mantém perfis esparsos e somente top-N picos por molécula."""
    def __init__(self, max_ref_peaks_per_mol: int, keep_molecule_rows: bool) -> None:
        self.max_peaks = _validate_non_negative_int(max_ref_peaks_per_mol, "max_ref_peaks_per_mol")
        self.keep_molecule_rows = keep_molecule_rows
        self.vec_sums: dict[str, dict[int, float]] = {}
        self.weight_sums: dict[str, float] = {}
        self.peak_heaps: dict[str, list[tuple[float, float]]] = {}
        self.molecule_rows: dict[str, dict[str, Any]] = {}
        self.rows_seen = 0

    def add_dataframe(self, frame: pd.DataFrame) -> None:
        required = {"normalized_smiles"}
        if not required.issubset(frame.columns):
            raise ValueError("train_df precisa conter a coluna 'normalized_smiles'.")
        for row in frame.itertuples(index=False):
            self.rows_seen += 1
            smiles, key, formula, exact_mass = canonicalize_tautomer_and_key14(getattr(row, "normalized_smiles", None))
            if not key or exact_mass is None:
                continue
            if self.keep_molecule_rows and key not in self.molecule_rows:
                self.molecule_rows[key] = {
                    "inchikey14": key, "smiles": smiles,
                    "molecular_formula": formula or getattr(row, "molecular_formula", ""),
                    "exact_mass": exact_mass,
                }
            mzs = getattr(row, "ms2_mzs", None)
            intensities = getattr(row, "ms2_normalized_intensities", None)
            pmz = getattr(row, "precursor_mz", None)
            weight = compute_spectrum_weight(mzs, intensities, pmz, getattr(row, "base_peak_intensity", None))
            indices, values = _spectrum_sparse_components(mzs, intensities, pmz)
            if indices.size:
                sums = self.vec_sums.setdefault(key, {})
                for idx, value in zip(indices.tolist(), values.tolist()):
                    sums[idx] = sums.get(idx, 0.0) + float(value) * weight
                self.weight_sums[key] = self.weight_sums.get(key, 0.0) + weight
            if self.max_peaks > 0:
                peak_mz, peak_int = _clean_peaks(mzs, intensities, pmz)
                if peak_mz.size:
                    heap = self.peak_heaps.setdefault(key, [])
                    for mz, intensity in zip(peak_mz.tolist(), peak_int.tolist()):
                        weighted = float(intensity) * weight
                        item = (weighted, float(mz))
                        if len(heap) < self.max_peaks:
                            heapq.heappush(heap, item)
                        elif weighted > heap[0][0]:
                            heapq.heapreplace(heap, item)

    def finish(self) -> tuple[dict[str, SparseProfile], dict[str, tuple[np.ndarray, np.ndarray]]]:
        profiles: dict[str, SparseProfile] = {}
        for key, sums in self.vec_sums.items():
            if not sums:
                continue
            idx = np.fromiter(sums.keys(), dtype=np.int32)
            vals = np.fromiter(sums.values(), dtype=np.float64).astype(np.float32)
            weight = self.weight_sums.get(key, 0.0)
            if weight > 0:
                vals /= np.float32(weight)
            norm = float(np.linalg.norm(vals))
            if norm > 0 and math.isfinite(norm):
                vals /= np.float32(norm)
                profiles[key] = SparseProfile(idx, vals)
        ref_peaks: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for key, heap in self.peak_heaps.items():
            if not heap:
                continue
            intensities = np.asarray([x[0] for x in heap], dtype=np.float64)
            mzs = np.asarray([x[1] for x in heap], dtype=np.float64)
            cleaned_mz, cleaned_int = _clean_peaks(mzs, intensities, rel_floor=0.002, max_peaks=self.max_peaks)
            if cleaned_mz.size:
                ref_peaks[key] = (cleaned_mz, cleaned_int)
        return profiles, ref_peaks


class SpectrumReferenceIndex:
    """Índice de moléculas por massa, com perfis e picos de referência esparsos."""
    def __init__(
        self, ref_df: pd.DataFrame,
        profiles_by_key14: dict[str, np.ndarray | SparseProfile] | None = None,
        ref_peaks_by_key14: dict[str, tuple[np.ndarray, np.ndarray]] | None = None,
    ) -> None:
        required = {"inchikey14", "smiles", "exact_mass"}
        if not isinstance(ref_df, pd.DataFrame) or not required.issubset(ref_df.columns):
            raise ValueError(f"ref_df precisa conter as colunas {required}.")
        clean = ref_df.dropna(subset=["inchikey14", "smiles", "exact_mass"]).copy()
        clean["inchikey14"] = clean["inchikey14"].astype(str).str.strip()
        clean["smiles"] = clean["smiles"].astype(str).str.strip()
        clean["exact_mass"] = pd.to_numeric(clean["exact_mass"], errors="coerce")
        clean = clean[(clean["inchikey14"] != "") & (clean["smiles"] != "") & np.isfinite(clean["exact_mass"]) & (clean["exact_mass"] > 0)]
        clean = clean.drop_duplicates("inchikey14", keep="first").sort_values("exact_mass", kind="mergesort").reset_index(drop=True)
        self.df = clean
        self.masses = clean["exact_mass"].to_numpy(dtype=np.float64)
        self.keys14 = clean["inchikey14"].tolist()
        self.smiles_list = clean["smiles"].tolist()
        self.profiles: dict[str, SparseProfile] = {}
        for key, profile in (profiles_by_key14 or {}).items():
            if isinstance(profile, SparseProfile):
                self.profiles[key] = profile
            else:
                dense = np.asarray(profile, dtype=np.float32).ravel()
                if dense.size != FEATURE_DIM:
                    raise ValueError(f"Perfil de {key} deve ter {FEATURE_DIM} posições.")
                indices = np.flatnonzero(dense)
                self.profiles[key] = SparseProfile(indices.astype(np.int32), dense[indices].copy())
        self.ref_peaks = ref_peaks_by_key14 or {}

    @classmethod
    def from_train_dataframe(
        cls, train_df: pd.DataFrame, *, ref_df: pd.DataFrame | None = None,
        max_ref_peaks_per_mol: int = 96,
    ) -> SpectrumReferenceIndex:
        if not isinstance(train_df, pd.DataFrame):
            raise TypeError("train_df deve ser um pandas.DataFrame.")
        accumulator = _IndexAccumulator(max_ref_peaks_per_mol, keep_molecule_rows=ref_df is None or ref_df.empty)
        accumulator.add_dataframe(train_df)
        profiles, peaks = accumulator.finish()
        base = ref_df.copy() if ref_df is not None and not ref_df.empty else pd.DataFrame(accumulator.molecule_rows.values())
        if base.empty:
            base = pd.DataFrame(columns=["inchikey14", "smiles", "exact_mass"])
        return cls(base, profiles, peaks)

    @classmethod
    def from_train_parquet(
        cls, train_path: str | Path, *, ref_df: pd.DataFrame | None = None,
        columns: list[str] | None = None, max_ref_peaks_per_mol: int = 96,
        batch_size: int = DEFAULT_PARQUET_BATCH_SIZE,
    ) -> SpectrumReferenceIndex:
        """Constrói índice lendo cada row group, sem materializar o treino completo."""
        batch_size = _validate_non_negative_int(batch_size, "batch_size")
        if batch_size == 0:
            raise ValueError("batch_size deve ser positivo.")
        parquet = pq.ParquetFile(train_path)
        wanted = columns or ["normalized_smiles", "molecular_formula", "ms2_mzs", "ms2_normalized_intensities", "precursor_mz", "base_peak_intensity"]
        available = [name for name in wanted if name in parquet.schema_arrow.names]
        if "normalized_smiles" not in available:
            raise ValueError("O Parquet de treino precisa conter 'normalized_smiles'.")
        accumulator = _IndexAccumulator(max_ref_peaks_per_mol, keep_molecule_rows=ref_df is None or ref_df.empty)
        for row_group in range(parquet.metadata.num_row_groups):
            table = parquet.read_row_group(row_group, columns=available)
            for batch in table.to_batches(max_chunksize=batch_size):
                accumulator.add_dataframe(batch.to_pandas())
            LOGGER.info("Índice: row group %d/%d processado (%d linhas).", row_group + 1, parquet.metadata.num_row_groups, accumulator.rows_seen)
        profiles, peaks = accumulator.finish()
        base = ref_df.copy() if ref_df is not None and not ref_df.empty else pd.DataFrame(accumulator.molecule_rows.values())
        if base.empty:
            base = pd.DataFrame(columns=["inchikey14", "smiles", "exact_mass"])
        LOGGER.info("Índice concluído: %d perfis esparsos e %d conjuntos de picos.", len(profiles), len(peaks))
        return cls(base, profiles, peaks)

    def _candidate_indices_in_window(self, target_mass: float, ppm: float) -> np.ndarray:
        low, high = ppm_mass_window(target_mass, ppm)
        left = int(np.searchsorted(self.masses, low, side="left"))
        right = int(np.searchsorted(self.masses, high, side="right"))
        return np.arange(left, right, dtype=np.int64)

    def rank_for_spectrum(
        self, *, precursor_mz: float | None, adduct: str | None = None,
        ionization_mode: str | None = None, ms2_mzs: Any = None,
        ms2_intensities: Any = None, ppm_tolerances: tuple[float, ...] = (10.0, 25.0, 100.0),
        min_candidates: int = TOP_K, top_n: int = TOP_K,
        rerank_pool: int = DEFAULT_RERANK_POOL, mz_tolerance: float = DEFAULT_MZ_TOLERANCE,
    ) -> list[tuple[str, str, float]]:
        limit = _validate_non_negative_int(top_n, "top_n")
        min_count = _validate_non_negative_int(min_candidates, "min_candidates")
        pool_size = _validate_non_negative_int(rerank_pool, "rerank_pool")
        mz_tolerance = _finite_non_negative(mz_tolerance, "mz_tolerance")
        if limit == 0 or self.masses.size == 0:
            return []
        if not isinstance(ppm_tolerances, (tuple, list)) or not ppm_tolerances:
            raise ValueError("ppm_tolerances deve ser uma sequência não vazia.")
        tolerances = tuple(_finite_non_negative(x, "ppm_tolerance") for x in ppm_tolerances)
        neutral_mass = precursor_mz_to_neutral_mass(precursor_mz, adduct=adduct, ionization_mode=ionization_mode)
        # Sem massa neutra confiável, não há base para selecionar candidatos.
        if neutral_mass is None:
            return []
        candidates = np.empty(0, dtype=np.int64)
        for tolerance in tolerances:
            candidates = self._candidate_indices_in_window(neutral_mass, tolerance)
            if candidates.size >= min_count:
                break
        # Não amplia para vizinhos arbitrários fora da janela máxima de massa.
        if candidates.size == 0:
            return []
        q_mz, q_int = _clean_peaks(ms2_mzs, ms2_intensities, precursor_mz)
        q_vec = spectrum_to_feature_vector(ms2_mzs, ms2_intensities, precursor_mz)
        has_query = bool(np.any(q_vec))
        stage1: list[tuple[str, str, float, float]] = []
        for idx in candidates:
            i = int(idx)
            key = self.keys14[i]
            error = mass_error_ppm(float(self.masses[i]), neutral_mass)
            mass_score = math.exp(-0.5 * (error / 8.0) ** 2) if math.isfinite(error) else 0.0
            profile = self.profiles.get(key)
            spec_score = max(0.0, profile.dot(q_vec)) if has_query and profile is not None else 0.0
            base = 0.80 * spec_score + 0.20 * mass_score if has_query and profile is not None else 0.25 * mass_score
            stage1.append((self.smiles_list[i], key, base, mass_score))
        stage1.sort(key=lambda x: (-x[2], x[1]))
        shortlist = stage1[:max(limit * 2, pool_size)]
        tail = stage1[len(shortlist):]
        ranked: list[tuple[str, str, float]] = []
        for smi, key, base, mass_score in shortlist:
            if q_mz.size and key in self.ref_peaks:
                ref_mz, ref_int = self.ref_peaks[key]
                cosine = _TOLERANT_COSINE_FN(q_mz, q_int, ref_mz, ref_int, mz_tolerance)
                score = 0.55 * cosine + 0.30 * base + 0.15 * mass_score
            else:
                score = base
            ranked.append((smi, key, score))
        ranked.extend((smi, key, base) for smi, key, base, _ in tail)
        ranked.sort(key=lambda x: (-x[2], x[1]))
        return deduplicate_candidates_by_key14(ranked, max_candidates=limit)

    def predict_dataframe(self, df: pd.DataFrame, *, id_col: str = "molecule_id", top_k: int = TOP_K) -> dict[str, list[str]]:
        k = _validate_non_negative_int(top_k, "top_k")
        if id_col not in df.columns:
            raise ValueError(f"Coluna '{id_col}' ausente no DataFrame.")
        _, aggregated = _aggregate_molecule_scores(df, self, id_col=id_col, top_k=k)
        return {
            mol_id: [key for _, key, _ in deduplicate_candidates_by_key14(
                sorted(((smi, key, score) for key, (smi, score) in values.items()), key=lambda x: (-x[2], x[1])), max_candidates=k
            )]
            for mol_id, values in aggregated.items()
        }


def _aggregate_molecule_scores(
    df: pd.DataFrame, index: SpectrumReferenceIndex, *, id_col: str, top_k: int,
) -> tuple[list[str], dict[str, dict[str, tuple[str, float]]]]:
    if id_col not in df.columns:
        raise ValueError(f"Coluna '{id_col}' ausente no DataFrame.")
    weights: dict[str, float] = {}
    spec_counts: dict[str, int] = {}
    weighted_sum: dict[str, dict[str, float]] = {}
    max_score: dict[str, dict[str, float]] = {}
    hits: dict[str, dict[str, int]] = {}
    smiles: dict[str, dict[str, str]] = {}
    ordered_ids: list[str] = []
    per_spectrum = max(top_k * 2, 50) if top_k > 0 else 0
    for row in df.itertuples(index=False):
        mol_id = str(getattr(row, id_col))
        if mol_id not in weights:
            ordered_ids.append(mol_id)
            weights[mol_id] = 0.0
            spec_counts[mol_id] = 0
            weighted_sum[mol_id] = {}
            max_score[mol_id] = {}
            hits[mol_id] = {}
            smiles[mol_id] = {}
        mzs, ints = getattr(row, "ms2_mzs", None), getattr(row, "ms2_normalized_intensities", None)
        pmz = getattr(row, "precursor_mz", None)
        spec_weight = compute_spectrum_weight(mzs, ints, pmz, getattr(row, "base_peak_intensity", None))
        weights[mol_id] += spec_weight
        spec_counts[mol_id] += 1
        if per_spectrum == 0:
            continue
        candidates = index.rank_for_spectrum(
            precursor_mz=pmz, adduct=getattr(row, "adduct", None),
            ionization_mode=getattr(row, "ionization_mode", None), ms2_mzs=mzs,
            ms2_intensities=ints, top_n=per_spectrum,
        )
        for smi, key, score in candidates:
            weighted_sum[mol_id][key] = weighted_sum[mol_id].get(key, 0.0) + score * spec_weight
            max_score[mol_id][key] = max(max_score[mol_id].get(key, -math.inf), score)
            hits[mol_id][key] = hits[mol_id].get(key, 0) + 1
            smiles[mol_id][key] = smi
    result: dict[str, dict[str, tuple[str, float]]] = {}
    for mol_id in ordered_ids:
        total_weight = weights[mol_id]
        n_spectra = max(1, spec_counts[mol_id])
        mol_candidates: dict[str, tuple[str, float]] = {}
        for key, weighted in weighted_sum[mol_id].items():
            mean_score = weighted / total_weight if total_weight > 0 else 0.0
            support = hits[mol_id][key] / n_spectra
            bonus = 0.05 * support if n_spectra > 1 else 0.0
            mol_candidates[key] = (smiles[mol_id][key], 0.65 * mean_score + 0.35 * max_score[mol_id][key] + bonus)
        result[mol_id] = mol_candidates
    return ordered_ids, result


def split_train_by_inchikey14(
    train_df: pd.DataFrame, *, test_size: float = 0.1, random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split por grupos moleculares; rejeita chaves ausentes em vez de agrupá-las juntas."""
    if "inchikey14" not in train_df.columns:
        raise ValueError("Coluna 'inchikey14' obrigatória para split agrupado.")
    if len(train_df) < 2:
        raise ValueError("train_df precisa de pelo menos 2 linhas para split.")
    if isinstance(test_size, (bool, np.bool_)) or not isinstance(test_size, (int, float, np.number)) or not 0 < float(test_size) < 1:
        raise ValueError("test_size deve estar entre 0 e 1.")
    groups = train_df["inchikey14"].astype("string").str.strip()
    if groups.isna().any() or groups.eq("").any():
        raise ValueError("inchikey14 contém valores ausentes ou vazios; corrija a identidade antes do split.")
    if groups.nunique() < 2:
        raise ValueError("É necessário pelo menos 2 grupos inchikey14 distintos para split.")
    splitter = GroupShuffleSplit(n_splits=1, test_size=float(test_size), random_state=random_state)
    train_idx, val_idx = next(splitter.split(train_df, groups=groups))
    train_part = train_df.iloc[train_idx].reset_index(drop=True)
    val_part = train_df.iloc[val_idx].reset_index(drop=True)
    if set(train_part["inchikey14"]).intersection(set(val_part["inchikey14"])):
        raise RuntimeError("Falha interna: houve sobreposição de InChIKey14 entre treino e validação.")
    return train_part, val_part


def build_submission_dataframe(
    test_df: pd.DataFrame, sample_submission_df: pd.DataFrame,
    index: SpectrumReferenceIndex, *, top_k: int = TOP_K,
) -> pd.DataFrame:
    """Gera submissão alinhada ao sample_submission; não inventa candidatos para completar top-k."""
    requested = _validate_non_negative_int(top_k, "top_k")
    k = min(requested, MAX_SUBMISSION_CANDIDATES)
    for name, frame in (("sample_submission_df", sample_submission_df), ("test_df", test_df)):
        if "molecule_id" not in frame.columns:
            raise ValueError(f"{name} precisa conter 'molecule_id'.")
    sample_ids = sample_submission_df["molecule_id"].astype(str)
    if sample_ids.duplicated().any():
        raise ValueError("sample_submission_df contém molecule_id duplicado.")
    test_ids = test_df["molecule_id"].astype(str)
    unexpected = set(test_ids) - set(sample_ids)
    if unexpected:
        raise ValueError(f"test_df contém molecule_id ausente no sample_submission_df: {sorted(unexpected)[:5]}")
    _, aggregate = _aggregate_molecule_scores(test_df, index, id_col="molecule_id", top_k=k)
    rows: list[dict[str, str]] = []
    for mol_id in sample_ids:
        candidates = aggregate.get(mol_id, {})
        ranked = sorted(((smi, key, score) for key, (smi, score) in candidates.items()), key=lambda x: (-x[2], x[1]))
        deduped = deduplicate_candidates_by_key14(ranked, max_candidates=k)
        rows.append({"molecule_id": mol_id, "smiles": ";".join(smi for smi, _, _ in deduped)})
    return pd.DataFrame(rows, columns=["molecule_id", "smiles"])


def _atomic_write_csv(frame: pd.DataFrame, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent)
    os.close(fd)
    temp_path = Path(temp_name)
    try:
        frame.to_csv(temp_path, index=False)
        os.replace(temp_path, destination)
    except Exception:
        temp_path.unlink(missing_ok=True)
        raise


def run_baseline_from_files(
    *, train_parquet: Path = Path("data/raw/train.parquet"),
    test_parquet: Path = Path("data/raw/test.parquet"),
    sample_submission_csv: Path = Path("data/raw/sample_submission.csv"),
    ref_parquet: Path = DEFAULT_REF_PATH, submission_out: Path = Path("submission.csv"),
    batch_size: int = DEFAULT_PARQUET_BATCH_SIZE,
) -> dict[str, Any]:
    """Constrói referência/índice com todos os row groups e grava a submissão atomicamente.

    A validação local é explicitamente retornada como None: uma validação honesta exige
    split molecular global antes de construir o índice, e não deve ser calculada usando
    apenas o primeiro row group ou consultando espectros presentes no próprio índice.
    """
    train_path, test_path, sample_path = Path(train_parquet), Path(test_parquet), Path(sample_submission_csv)
    for path in (train_path, test_path, sample_path):
        if not path.is_file():
            raise FileNotFoundError(path)
    ref_path = Path(ref_parquet)
    ref_df = build_molecules_ref(train_path, ref_path) if not ref_path.is_file() else load_molecules_ref(ref_path)
    index = SpectrumReferenceIndex.from_train_parquet(train_path, ref_df=ref_df, batch_size=batch_size)
    test_parquet_file = pq.ParquetFile(test_path)
    test_df = test_parquet_file.read().to_pandas()
    sample = pd.read_csv(sample_path, dtype={"molecule_id": "string"})
    submission = build_submission_dataframe(test_df, sample, index, top_k=TOP_K)
    output = Path(submission_out).expanduser().resolve()
    _atomic_write_csv(submission, output)
    return {
        "ref_molecules": len(ref_df),
        "indexed_molecules": len(index.keys14),
        "profiled_molecules": len(index.profiles),
        "val_mrr_at_25": None,
        "validation_status": "não calculada: requer split molecular global independente",
        "submission_rows": len(submission),
        "submission_path": str(output),
    }