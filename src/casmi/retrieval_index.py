from __future__ import annotations

import math
import tempfile
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from .adducts import (
    mass_error_ppm,
    normalize_adduct_label,
    ppm_mass_window,
    precursor_mz_to_neutral_mass,
)
from .baseline_pipeline import spectrum_to_feature_vector

_DEFAULT_SCORE_BATCH_SIZE = 50_000
_PROTON_MASS = 1.007276
_FLOAT32_MAX = float(np.finfo(np.float32).max)


def _valid_positive_float(value: Any) -> float | None:
    """Converte um valor em float positivo e finito; retorna None se inválido."""
    if value is None or isinstance(value, (bool, np.bool_)):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) and number > 0.0 else None


def _estimate_neutral_mass(
    precursor_mz: float | None,
    adduct: str | None = None,
    ionization_mode: str | None = None,
) -> float | None:
    """Estima a massa neutra usando a conversão química central do projeto."""
    pmz = _valid_positive_float(precursor_mz)
    if pmz is None:
        return None

    try:
        adduct_norm = normalize_adduct_label(adduct) if adduct else None
    except (TypeError, ValueError):
        adduct_norm = None

    normalized_mode = str(ionization_mode).strip().lower() if ionization_mode is not None else ""
    try:
        neutral = precursor_mz_to_neutral_mass(
            pmz,
            adduct=adduct_norm or adduct,
            ionization_mode=ionization_mode,
        )
        result = _valid_positive_float(neutral)
        if result is not None:
            return result
    except (TypeError, ValueError, ArithmeticError, OverflowError):
        pass

    normalized_adduct = str(adduct_norm or adduct or "").strip()
    if normalized_adduct in {"[M+H]+", "[M+H]1+"}:
        return pmz - _PROTON_MASS if pmz > _PROTON_MASS else None
    if normalized_adduct in {"[M-H]-", "[M-H]1-"}:
        return pmz + _PROTON_MASS
    if not normalized_adduct:
        if normalized_mode.startswith("pos"):
            return pmz - _PROTON_MASS if pmz > _PROTON_MASS else None
        if normalized_mode.startswith("neg"):
            return pmz + _PROTON_MASS
    return None


def _normalize_key(value: Any) -> str:
    """Normaliza uma chave textual, tratando valores ausentes do pandas/NumPy."""
    if value is None:
        return ""
    try:
        missing = pd.isna(value)
        if isinstance(missing, (bool, np.bool_)) and missing:
            return ""
    except (TypeError, ValueError):
        pass
    key = str(value).strip()
    return "" if key.lower() in {"", "nan", "none", "null", "<na>"} else key


def _normalize_smiles(value: Any) -> str:
    """Normaliza um SMILES textual, tratando valores ausentes."""
    return _normalize_key(value)


def _validate_positive_int(value: Any, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value <= 0:
        raise ValueError(f"{name} deve ser inteiro positivo.")
    return int(value)


def _normalize_tolerances(values: Iterable[float]) -> tuple[float, ...]:
    if isinstance(values, (str, bytes)):
        raise ValueError("ppm_tolerances precisa ser uma sequência numérica.")
    try:
        raw_values = list(values)
    except TypeError as exc:
        raise ValueError("ppm_tolerances precisa ser uma sequência numérica.") from exc
    if not raw_values:
        raise ValueError("ppm_tolerances precisa conter pelo menos uma tolerância.")

    normalized: set[float] = set()
    for tolerance in raw_values:
        if isinstance(tolerance, (bool, np.bool_)):
            raise ValueError("Tolerâncias ppm precisam ser positivas e finitas.")
        try:
            value = float(tolerance)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("Tolerâncias ppm precisam ser numéricas.") from exc
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError("Tolerâncias ppm precisam ser positivas e finitas.")
        normalized.add(value)
    return tuple(sorted(normalized))


def _validate_real_numeric_array(array: np.ndarray, name: str) -> None:
    """Valida tipo, valores finitos e faixa float32 sem converter a matriz inteira."""
    if not isinstance(array, np.ndarray):
        raise TypeError(f"{name} precisa ser numpy.ndarray.")
    if not np.issubdtype(array.dtype, np.number) or np.issubdtype(array.dtype, np.complexfloating):
        raise TypeError(f"{name} precisa conter valores numéricos reais.")

    for start in range(0, len(array), _DEFAULT_SCORE_BATCH_SIZE):
        block = array[start : start + _DEFAULT_SCORE_BATCH_SIZE]
        try:
            finite = np.isfinite(block)
        except TypeError as exc:
            raise TypeError(f"{name} precisa conter valores numéricos reais.") from exc
        if not finite.all():
            raise ValueError(f"{name} contém valores NaN ou infinitos.")
        # Comparações diretas evitam np.abs em inteiros unsigned e não geram
        # overflow; a conversão só ocorre depois desta validação.
        if np.any(block > _FLOAT32_MAX) or np.any(block < -_FLOAT32_MAX):
            raise ValueError(f"{name} contém valores fora da faixa representável em float32.")


def _as_float32_vector(value: Any, name: str) -> np.ndarray:
    """Valida um vetor real antes de convertê-lo para float32."""
    try:
        raw = np.asarray(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise TypeError(f"{name} precisa ser um vetor numérico real.") from exc
    if raw.ndim != 1:
        raise ValueError(f"{name} precisa ser unidimensional.")
    _validate_real_numeric_array(raw, name)
    return np.asarray(raw, dtype=np.float32)


class RetrievalIndex:
    """Índice de espectros com filtro de massa, similaridade cosseno e persistência.

    Os vetores podem residir em memória ou em um arquivo memmap temporário.
    Os metadados permanecem em um DataFrame para preservar a interface pública.
    A busca com massa válida é estrita: não amplia a busca para fora da maior
    tolerância ppm solicitada.
    """

    def __init__(self, vectors: np.ndarray, metadata: pd.DataFrame) -> None:
        if not isinstance(vectors, np.ndarray):
            raise TypeError("vectors precisa ser numpy.ndarray.")
        if not isinstance(metadata, pd.DataFrame):
            raise TypeError("metadata precisa ser pandas.DataFrame.")
        if vectors.ndim != 2:
            raise ValueError("vectors precisa ser uma matriz bidimensional.")
        if vectors.shape[0] != len(metadata):
            raise ValueError("Quantidade de vetores e metadados deve coincidir.")
        if vectors.shape[0] > 0 and vectors.shape[1] == 0:
            raise ValueError("Vetores não vazios precisam ter ao menos uma dimensão.")

        # Validar antes do cast evita RuntimeWarning/overflow para valores como
        # 1e100 e permite preservar a matriz quando ela já é float32/memmap.
        _validate_real_numeric_array(vectors, "vectors")
        self.vectors = np.asarray(vectors, dtype=np.float32)
        self.metadata = metadata.reset_index(drop=True).copy()
        self._temporary_storage: tempfile.TemporaryDirectory[str] | None = None
        self._closed = False

        # Defesa adicional: garante a validade também após a representação final.
        for start in range(0, len(self.vectors), _DEFAULT_SCORE_BATCH_SIZE):
            block = self.vectors[start : start + _DEFAULT_SCORE_BATCH_SIZE]
            if not np.isfinite(block).all():
                raise ValueError("vectors contém valores NaN ou infinitos após conversão para float32.")

        self._prepare_masses()
        self._prepare_vector_norms()

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("Este RetrievalIndex já foi fechado.")

    @staticmethod
    def _find_memmap_owner(array: np.ndarray) -> np.memmap | None:
        current: Any = array
        visited: set[int] = set()
        while current is not None and id(current) not in visited:
            visited.add(id(current))
            if isinstance(current, np.memmap):
                return current
            current = getattr(current, "base", None)
        return None

    def close(self) -> None:
        """Fecha o mapeamento de vetores e remove seu diretório temporário."""
        if self._closed:
            return

        temp_dir = self._temporary_storage
        self._temporary_storage = None
        try:
            owner = self._find_memmap_owner(self.vectors)
            if owner is not None:
                try:
                    owner.flush()
                finally:
                    mmap_handle = getattr(owner, "_mmap", None)
                    if mmap_handle is not None and not mmap_handle.closed:
                        mmap_handle.close()
        finally:
            if temp_dir is not None:
                temp_dir.cleanup()
            self._closed = True

    def __enter__(self) -> "RetrievalIndex":
        self._ensure_open()
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self.close()

    def _prepare_masses(self) -> None:
        count = len(self.metadata)
        masses = np.full(count, np.nan, dtype=np.float64)

        if "exact_mass" in self.metadata.columns:
            exact_mass = pd.to_numeric(self.metadata["exact_mass"], errors="coerce").to_numpy(dtype=np.float64)
            valid = np.isfinite(exact_mass) & (exact_mass > 0.0)
            masses[valid] = exact_mass[valid]

        missing = ~np.isfinite(masses)
        if np.any(missing) and "precursor_mz" in self.metadata.columns:
            precursor_values = self.metadata["precursor_mz"].to_numpy()
            adduct_values = self.metadata["adduct"].to_numpy() if "adduct" in self.metadata.columns else [None] * count
            mode_values = self.metadata["ionization_mode"].to_numpy() if "ionization_mode" in self.metadata.columns else [None] * count
            for idx in np.flatnonzero(missing):
                estimate = _estimate_neutral_mass(precursor_values[idx], adduct_values[idx], mode_values[idx])
                if estimate is not None:
                    masses[idx] = estimate

        self.item_masses = masses
        valid_positions = np.flatnonzero(np.isfinite(masses) & (masses > 0.0))
        order = np.argsort(masses[valid_positions], kind="mergesort")
        self._sorted_indices = valid_positions[order].astype(np.int64, copy=False)
        self._sorted_masses = masses[self._sorted_indices]

    def _prepare_vector_norms(self) -> None:
        # float64 evita overflow no cálculo, mas limita o bloco por quantidade
        # de elementos para não materializar dezenas de milhares de espectros
        # largos em RAM de uma só vez.
        norms = np.empty(len(self.vectors), dtype=np.float64)
        dimension = max(1, int(self.vectors.shape[1]))
        rows_per_block = max(1, min(_DEFAULT_SCORE_BATCH_SIZE, 1_000_000 // dimension))
        for start in range(0, len(self.vectors), rows_per_block):
            end = min(start + rows_per_block, len(self.vectors))
            block = np.asarray(self.vectors[start:end], dtype=np.float64)
            norms[start:end] = np.linalg.norm(block, axis=1)
        # Norma zero permanece representada por 1 para evitar divisão por zero.
        self._row_norms = np.where(norms > 0.0, norms, 1.0)

    @classmethod
    def build_from_train_parquet(
        cls,
        train_path: str | Path,
        batch_size: int = 25_000,
    ) -> "RetrievalIndex":
        """Constrói o índice em lotes, gravando os vetores em arquivo memmap.

        A matriz vetorial não é mantida integralmente em RAM durante a construção.
        Os metadados são acumulados em listas colunares (menos custosas que uma
        lista de milhões de dicionários), mas o DataFrame final ainda ocupa RAM.
        """
        _validate_positive_int(batch_size, "batch_size")
        parquet_path = Path(train_path)
        if not parquet_path.is_file():
            raise FileNotFoundError(f"Arquivo de treinamento não encontrado: {parquet_path}")

        parquet_file = pq.ParquetFile(parquet_path)
        required_columns = {"ms2_mzs", "ms2_normalized_intensities", "precursor_mz"}
        available_columns = set(parquet_file.schema_arrow.names)
        missing_columns = required_columns - available_columns
        if missing_columns:
            raise ValueError("Colunas obrigatórias ausentes no Parquet: " + ", ".join(sorted(missing_columns)))

        optional_columns = [
            "molecule_id", "inchikey14", "normalized_smiles", "smiles", "formula",
            "precursor_mz", "exact_mass", "adduct", "ionization_mode",
        ]
        columns = [column for column in optional_columns if column in available_columns]
        for column in required_columns:
            if column not in columns:
                columns.append(column)

        total_rows = int(parquet_file.metadata.num_rows)
        temporary_directory = tempfile.TemporaryDirectory(prefix="casmi_retrieval_")
        memmap_path = Path(temporary_directory.name) / "vectors.dat"
        vectors: np.memmap | None = None
        metadata_columns: dict[str, list[Any]] = {
            column: [] for column in optional_columns if column in available_columns
        }
        vector_dimension: int | None = None
        current_position = 0

        try:
            for batch in parquet_file.iter_batches(batch_size=int(batch_size), columns=columns):
                data = batch.to_pydict()
                mz_values = data["ms2_mzs"]
                intensity_values = data["ms2_normalized_intensities"]
                precursor_values = data["precursor_mz"]
                batch_rows = len(precursor_values)

                for i in range(batch_rows):
                    vector = _as_float32_vector(
                        spectrum_to_feature_vector(
                            mz_values[i], intensity_values[i], precursor_mz=precursor_values[i]
                        ),
                        "vetor espectral",
                    )
                    if vector_dimension is None:
                        vector_dimension = int(vector.size)
                        if vector_dimension == 0:
                            raise ValueError("spectrum_to_feature_vector retornou vetor vazio.")
                        if total_rows:
                            vectors = np.memmap(
                                memmap_path,
                                dtype=np.float32,
                                mode="w+",
                                shape=(total_rows, vector_dimension),
                            )
                    elif vector.size != vector_dimension:
                        raise ValueError("Dimensão inconsistente entre vetores espectrais.")

                    if vectors is not None:
                        vectors[current_position] = vector
                    current_position += 1

                for column in metadata_columns:
                    metadata_columns[column].extend(data[column])

            if current_position != total_rows:
                raise ValueError(
                    "Quantidade de registros processados diferente do total informado pelo Parquet "
                    f"({current_position} != {total_rows})."
                )

            if vectors is not None:
                vectors.flush()
                matrix: np.ndarray = vectors
            else:
                matrix = np.empty((0, 0), dtype=np.float32)

            metadata = pd.DataFrame(metadata_columns)
            index = cls(vectors=matrix, metadata=metadata)
            index._temporary_storage = temporary_directory
            return index
        except Exception:
            if vectors is not None:
                try:
                    vectors.flush()
                finally:
                    mmap_handle = getattr(vectors, "_mmap", None)
                    if mmap_handle is not None and not mmap_handle.closed:
                        mmap_handle.close()
            temporary_directory.cleanup()
            raise

    def _find_mass_candidates(
        self,
        target_mass: float,
        ppm_tolerances: tuple[float, ...],
        top_k: int,
    ) -> np.ndarray:
        """Retorna candidatos dentro da maior janela ppm solicitada.

        As janelas são progressivas: a primeira que contém pelo menos top_k
        registros é utilizada. Se nenhuma atingir top_k, retorna todos os
        registros dentro da maior janela. Nunca retorna massas fora da janela.
        """
        _validate_positive_int(top_k, "top_k")
        if len(self._sorted_masses) == 0:
            return np.empty(0, dtype=np.int64)

        for tolerance in ppm_tolerances:
            low, high = ppm_mass_window(target_mass, tolerance)
            left = int(np.searchsorted(self._sorted_masses, low, side="left"))
            right = int(np.searchsorted(self._sorted_masses, high, side="right"))
            if right > left:
                candidates = self._sorted_indices[left:right]
                if len(candidates) >= top_k or tolerance == ppm_tolerances[-1]:
                    return candidates
        return np.empty(0, dtype=np.int64)

    def _score_candidates(
        self,
        candidate_positions: np.ndarray,
        query_vector: np.ndarray,
        query_norm: float,
    ) -> np.ndarray:
        """Calcula similaridade cosseno em blocos, sem matriz intermediária global."""
        scores = np.zeros(len(candidate_positions), dtype=np.float32)
        if query_norm <= 0.0 or not math.isfinite(query_norm) or len(candidate_positions) == 0:
            return scores

        dimension = max(1, int(self.vectors.shape[1]))
        rows_per_block = max(1, min(_DEFAULT_SCORE_BATCH_SIZE, 1_000_000 // dimension))
        query_float64 = query_vector.astype(np.float64, copy=False)
        for start in range(0, len(candidate_positions), rows_per_block):
            end = min(start + rows_per_block, len(candidate_positions))
            positions = candidate_positions[start:end]
            # A conversão para float64 fica limitada a um bloco pequeno; isso
            # evita overflow no produto sem criar uma cópia global dos candidatos.
            block = np.asarray(self.vectors[positions], dtype=np.float64)
            norms = self._row_norms[positions]
            denominator = np.maximum(norms * query_norm, 1e-12)
            similarities = (block @ query_float64) / denominator
            scores[start:end] = np.clip(similarities, 0.0, 1.0).astype(np.float32)
        return scores

    def search_spectrum(
        self,
        *,
        precursor_mz: float | None,
        adduct: str | None = None,
        ionization_mode: str | None = None,
        ms2_mzs: Any = None,
        ms2_intensities: Any = None,
        ppm_tolerances: tuple[float, ...] = (10.0, 25.0, 100.0),
        top_k: int = 100,
        exclude_inchikey14: str | None = None,
    ) -> list[dict[str, Any]]:
        """Busca e consolida candidatos por inchikey14.

        Quando a massa neutra da consulta é conhecida, somente candidatos
        dentro das janelas ppm configuradas são considerados. Sem massa neutra
        válida, a busca é espectral sobre todo o índice.
        """
        self._ensure_open()
        _validate_positive_int(top_k, "top_k")
        tolerances = _normalize_tolerances(ppm_tolerances)
        if len(self.metadata) == 0:
            return []

        target_mass = _estimate_neutral_mass(precursor_mz, adduct=adduct, ionization_mode=ionization_mode)
        query_vector = _as_float32_vector(
            spectrum_to_feature_vector(ms2_mzs, ms2_intensities, precursor_mz=precursor_mz),
            "vetor da consulta",
        )
        if len(self.vectors) and self.vectors.shape[1] != query_vector.size:
            raise ValueError("Dimensão do vetor de consulta diferente da dimensão dos vetores indexados.")

        query_norm = float(np.linalg.norm(query_vector.astype(np.float64, copy=False)))
        if target_mass is not None:
            candidate_positions = self._find_mass_candidates(target_mass, tolerances, top_k)
        else:
            candidate_positions = np.arange(len(self.metadata), dtype=np.int64)
        if len(candidate_positions) == 0:
            return []

        cosine_scores = self._score_candidates(candidate_positions, query_vector, query_norm)
        key_values = (
            self.metadata["inchikey14"].to_numpy()
            if "inchikey14" in self.metadata
            else np.full(len(self.metadata), "", dtype=object)
        )
        if "normalized_smiles" in self.metadata:
            smiles_values = self.metadata["normalized_smiles"].to_numpy()
        elif "smiles" in self.metadata:
            smiles_values = self.metadata["smiles"].to_numpy()
        else:
            smiles_values = np.full(len(self.metadata), "", dtype=object)
        formula_values = (
            self.metadata["formula"].to_numpy()
            if "formula" in self.metadata
            else np.full(len(self.metadata), "", dtype=object)
        )

        excluded_key = _normalize_key(exclude_inchikey14)
        best_by_key: dict[str, dict[str, Any]] = {}
        for score_idx, row_position in enumerate(candidate_positions):
            row_idx = int(row_position)
            key14 = _normalize_key(key_values[row_idx])
            smiles = _normalize_smiles(smiles_values[row_idx])
            if not key14 or not smiles or (excluded_key and key14 == excluded_key):
                continue

            raw_mass = self.item_masses[row_idx]
            item_mass = float(raw_mass) if math.isfinite(float(raw_mass)) and raw_mass > 0.0 else None
            if target_mass is not None and item_mass is not None:
                ppm_error: float | None = float(mass_error_ppm(item_mass, target_mass))
                mass_score = float(math.exp(-0.5 * (ppm_error / 8.0) ** 2))
            else:
                ppm_error = None
                mass_score = 0.0

            cosine_score = float(cosine_scores[score_idx])
            total_score = cosine_score if target_mass is None else 0.75 * cosine_score + 0.25 * mass_score
            hit = {
                "inchikey14": key14,
                "smiles": smiles,
                "formula": _normalize_key(formula_values[row_idx]),
                "exact_mass": item_mass if item_mass is not None else 0.0,
                "mass_error_ppm": ppm_error,
                "mass_score": mass_score,
                "cosine_score": cosine_score,
                "score": float(total_score),
                "support_count": 1,
            }
            previous = best_by_key.get(key14)
            if previous is None:
                best_by_key[key14] = hit
            else:
                support_count = int(previous["support_count"]) + 1
                if hit["score"] > previous["score"]:
                    hit["support_count"] = support_count
                    best_by_key[key14] = hit
                else:
                    previous["support_count"] = support_count

        hits = list(best_by_key.values())
        hits.sort(key=lambda item: (-item["score"], item["inchikey14"]))
        ranked_hits = hits[:top_k]
        for rank, item in enumerate(ranked_hits, start=1):
            item["candidate_rank"] = rank
        return ranked_hits

    def save(self, path: str | Path) -> None:
        """Persiste vetores em NPZ e metadados em Parquet usando arquivos temporários."""
        self._ensure_open()
        base_path = Path(path)
        base_path.parent.mkdir(parents=True, exist_ok=True)
        npz_file = Path(f"{base_path}.npz")
        parquet_file = Path(f"{base_path}.parquet")
        npz_temp: Path | None = None
        parquet_temp: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(dir=base_path.parent, suffix=".npz", delete=False) as temp_file:
                npz_temp = Path(temp_file.name)
                np.savez_compressed(temp_file, vectors=self.vectors)
            with tempfile.NamedTemporaryFile(dir=base_path.parent, suffix=".parquet", delete=False) as temp_file:
                parquet_temp = Path(temp_file.name)
            self.metadata.to_parquet(parquet_temp, index=False)
            # Cada arquivo é substituído atomicamente no mesmo filesystem.
            npz_temp.replace(npz_file)
            npz_temp = None
            parquet_temp.replace(parquet_file)
            parquet_temp = None
        finally:
            if npz_temp is not None:
                npz_temp.unlink(missing_ok=True)
            if parquet_temp is not None:
                parquet_temp.unlink(missing_ok=True)

    @classmethod
    def load(cls, path: str | Path) -> "RetrievalIndex":
        """Carrega um índice previamente salvo em NPZ e Parquet."""
        base_path = Path(path)
        npz_file = Path(f"{base_path}.npz")
        parquet_file = Path(f"{base_path}.parquet")
        if not npz_file.is_file():
            raise FileNotFoundError(f"Arquivo não encontrado: {npz_file}")
        if not parquet_file.is_file():
            raise FileNotFoundError(f"Arquivo não encontrado: {parquet_file}")
        with np.load(npz_file, allow_pickle=False) as data:
            if "vectors" not in data.files:
                raise ValueError("O arquivo NPZ não contém a matriz 'vectors'.")
            # Não converter aqui: o construtor precisa validar a faixa original
            # antes do cast, evitando overflow silencioso na etapa de carregamento.
            vectors = data["vectors"]
        metadata = pd.read_parquet(parquet_file)
        return cls(vectors=vectors, metadata=metadata)