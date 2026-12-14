from __future__ import annotations

import numpy as np


def _as_1d_float_array(values, name: str) -> np.ndarray:
    """Converte valores numéricos em um vetor float64 unidimensional."""
    if isinstance(values, (bool, np.bool_)):
        raise ValueError(f"{name} precisa conter valores numéricos.")
    try:
        array = np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} precisa conter valores numéricos.") from exc
    if array.ndim != 1:
        raise ValueError(f"{name} precisa ser um vetor unidimensional.")
    return array


def _validate_nonnegative_number(value, name: str) -> float:
    """Valida um número real, finito e não negativo."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise TypeError(f"{name} precisa ser numérico.")
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} precisa ser numérico.") from exc
    if not np.isfinite(result) or result < 0.0:
        raise ValueError(f"{name} precisa ser finito e não negativo.")
    return result


def _validate_positive_number(value, name: str) -> float:
    """Valida um número real, finito e estritamente positivo."""
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} precisa ser numérico.")
    if not isinstance(value, (int, float, np.integer, np.floating)):
        try:
            result = float(value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"{name} precisa ser numérico.") from exc
    else:
        result = float(value)
    if not np.isfinite(result) or result <= 0.0:
        raise ValueError(f"{name} precisa ser finito e maior que zero.")
    return result


def _empty_spectrum() -> tuple[np.ndarray, np.ndarray]:
    """Retorna dois vetores vazios e independentes em float32."""
    return np.array([], dtype=np.float32), np.array([], dtype=np.float32)


def clean_spectrum(
    mzs,
    intensities,
    precursor_mz=None,
    relative_floor: float = 0.01,
    max_peaks: int = 128,
    precursor_tolerance_da: float = 2.0,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Limpa um espectro MS/MS preservando o alinhamento entre m/z e intensidade.

    Remove valores não finitos ou não positivos, aplica opcionalmente um limite
    superior baseado no precursor, normaliza as intensidades pelo maior pico,
    aplica um limiar relativo, limita a quantidade de picos e ordena por m/z.

    O filtro do precursor mantém picos com:
        mz <= precursor_mz + precursor_tolerance_da

    Retorna dois vetores float32, ordenados por m/z.
    """
    if isinstance(relative_floor, (bool, np.bool_)) or not isinstance(
        relative_floor, (int, float, np.integer, np.floating)
    ):
        raise TypeError("relative_floor precisa ser numérico.")
    floor_val = float(relative_floor)
    if not np.isfinite(floor_val) or not (0.0 <= floor_val <= 1.0):
        raise ValueError("relative_floor precisa estar entre 0 e 1.")

    if isinstance(max_peaks, (bool, np.bool_)) or not isinstance(
        max_peaks, (int, np.integer)
    ):
        raise TypeError("max_peaks precisa ser um número inteiro.")
    max_peaks_int = int(max_peaks)
    if max_peaks_int <= 0:
        raise ValueError("max_peaks precisa ser maior que zero.")

    tol_da = _validate_nonnegative_number(
        precursor_tolerance_da, "precursor_tolerance_da"
    )

    pmz_val: float | None = None
    if precursor_mz is not None:
        pmz_val = _validate_positive_number(precursor_mz, "precursor_mz")

    if mzs is None or intensities is None:
        return _empty_spectrum()

    mz = _as_1d_float_array(mzs, "mzs")
    it = _as_1d_float_array(intensities, "intensities")
    if len(mz) != len(it):
        raise ValueError("mzs e intensities precisam ter o mesmo tamanho.")
    if mz.size == 0:
        return _empty_spectrum()

    valid = np.isfinite(mz) & np.isfinite(it) & (mz > 0.0) & (it > 0.0)
    if pmz_val is not None:
        upper_mass = pmz_val + tol_da
        valid &= mz <= upper_mass

    mz = mz[valid]
    it = it[valid]
    if mz.size == 0:
        return _empty_spectrum()

    max_it = float(it.max())
    if not np.isfinite(max_it) or max_it <= 0.0:
        return _empty_spectrum()

    it = it / max_it
    keep = it >= floor_val
    mz = mz[keep]
    it = it[keep]

    if mz.size > max_peaks_int:
        selected = np.argsort(-it, kind="stable")[:max_peaks_int]
        mz = mz[selected]
        it = it[selected]

    order = np.argsort(mz, kind="stable")
    return mz[order].astype(np.float32), it[order].astype(np.float32)


def cosine_similarity_tolerance(
    query_mz,
    query_i,
    ref_mz,
    ref_i,
    tolerance_da: float = 0.02,
) -> float:
    """
    Calcula similaridade por cosseno com pareamento guloso de picos.

    Um par é elegível quando abs(query_mz - ref_mz) <= tolerance_da.
    Prioridades: menor erro de massa, maior produto de intensidades e, em
    empates, menores índices de consulta e referência.

    Cada pico participa de no máximo um pareamento. O método é guloso,
    determinístico, mas não garante uma atribuição global ótima.
    """
    tol = _validate_nonnegative_number(tolerance_da, "tolerance_da")

    q_mz = _as_1d_float_array(query_mz, "query_mz")
    q_i = _as_1d_float_array(query_i, "query_i")
    r_mz = _as_1d_float_array(ref_mz, "ref_mz")
    r_i = _as_1d_float_array(ref_i, "ref_i")

    if len(q_mz) != len(q_i):
        raise ValueError("query_mz e query_i precisam ter o mesmo tamanho.")
    if len(r_mz) != len(r_i):
        raise ValueError("ref_mz e ref_i precisam ter o mesmo tamanho.")

    if not (
        np.isfinite(q_mz).all()
        and np.isfinite(q_i).all()
        and np.isfinite(r_mz).all()
        and np.isfinite(r_i).all()
    ):
        raise ValueError("Os vetores de entrada não podem conter NaN ou infinito.")

    if (
        (q_mz <= 0.0).any()
        or (r_mz <= 0.0).any()
        or (q_i < 0.0).any()
        or (r_i < 0.0).any()
    ):
        raise ValueError("m/z precisa ser positivo e intensidades não negativas.")

    if q_mz.size == 0 or r_mz.size == 0:
        return 0.0

    q_scale = float(q_i.max())
    r_scale = float(r_i.max())
    if q_scale <= 0.0 or r_scale <= 0.0 or not np.isfinite(q_scale) or not np.isfinite(r_scale):
        return 0.0

    q_scaled = q_i / q_scale
    r_scaled = r_i / r_scale
    q_norm = float(np.linalg.norm(q_scaled))
    r_norm = float(np.linalg.norm(r_scaled))
    denominator = q_norm * r_norm
    if denominator <= 0.0 or not np.isfinite(denominator):
        return 0.0

    ref_order = np.argsort(r_mz, kind="stable")
    sorted_ref_mz = r_mz[ref_order]

    candidate_query: list[int] = []
    candidate_ref: list[int] = []
    candidate_error: list[float] = []
    candidate_product: list[float] = []

    for query_index, query_mass in enumerate(q_mz):
        left = int(np.searchsorted(sorted_ref_mz, query_mass - tol, side="left"))
        right = int(np.searchsorted(sorted_ref_mz, query_mass + tol, side="right"))
        for sorted_index in range(left, right):
            ref_index = int(ref_order[sorted_index])
            error = abs(float(query_mass - r_mz[ref_index]))
            candidate_query.append(query_index)
            candidate_ref.append(ref_index)
            candidate_error.append(error)
            candidate_product.append(float(q_scaled[query_index] * r_scaled[ref_index]))

    if not candidate_query:
        return 0.0

    query_indices = np.asarray(candidate_query, dtype=np.int64)
    ref_indices = np.asarray(candidate_ref, dtype=np.int64)
    errors = np.asarray(candidate_error, dtype=np.float64)
    products = np.asarray(candidate_product, dtype=np.float64)

    order = np.lexsort((ref_indices, query_indices, -products, errors))

    used_query: set[int] = set()
    used_ref: set[int] = set()
    dot_product = 0.0
    for position in order:
        query_index = int(query_indices[position])
        ref_index = int(ref_indices[position])
        if query_index in used_query or ref_index in used_ref:
            continue
        used_query.add(query_index)
        used_ref.add(ref_index)
        dot_product += float(q_scaled[query_index] * r_scaled[ref_index])

    return float(np.clip(dot_product / denominator, 0.0, 1.0))