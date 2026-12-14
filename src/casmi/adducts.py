"""Conversão de precursor_mz e adutos MS/MS para massa neutra esperada e tolerância ppm."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

# Massas monoisotópicas exatas (Da)
PROTON_MASS = 1.007276466812
ELECTRON_MASS = 0.000548579909
NA_MASS = 22.9897692820
K_MASS = 38.9637064864
NH4_MASS = 18.0338230550
WATER_MASS = 18.0105646837
FORMIC_ACID_MASS = 46.0054793036
ACETIC_ACID_MASS = 60.0211293678
ACN_MASS = 41.0265491015
CL_MASS = 34.9688526820


@dataclass(frozen=True)
class AdductSpec:
    """Especificação de aduto: m/z = (mult * M + offset) / abs_charge."""

    mult: float
    offset: float
    abs_charge: float


# Mapeamento normalizado de adutos comuns em LC-MS/MS
_ADDUCT_SPECS: dict[str, AdductSpec] = {
    "[M+H]+": AdductSpec(1.0, PROTON_MASS, 1.0),
    "[M-H]-": AdductSpec(1.0, -PROTON_MASS, 1.0),
    "[M+Na]+": AdductSpec(1.0, NA_MASS, 1.0),
    "[M+K]+": AdductSpec(1.0, K_MASS, 1.0),
    "[M+NH4]+": AdductSpec(1.0, NH4_MASS, 1.0),
    "[M+H-H2O]+": AdductSpec(1.0, PROTON_MASS - WATER_MASS, 1.0),
    "[M+CH3CN+H]+": AdductSpec(1.0, ACN_MASS + PROTON_MASS, 1.0),
    "[M+ACN+H]+": AdductSpec(1.0, ACN_MASS + PROTON_MASS, 1.0),
    "[2M+H]+": AdductSpec(2.0, PROTON_MASS, 1.0),
    "[2M-H]-": AdductSpec(2.0, -PROTON_MASS, 1.0),
    "[2M+Na]+": AdductSpec(2.0, NA_MASS, 1.0),
    "[2M+NH4]+": AdductSpec(2.0, NH4_MASS, 1.0),
    "[3M+H]+": AdductSpec(3.0, PROTON_MASS, 1.0),
    "[3M-H]-": AdductSpec(3.0, -PROTON_MASS, 1.0),
    "[M+CH2O2-H]-": AdductSpec(1.0, FORMIC_ACID_MASS - PROTON_MASS, 1.0),
    "[M+HCOO]-": AdductSpec(1.0, FORMIC_ACID_MASS - PROTON_MASS, 1.0),
    "[M+C2H4O2-H]-": AdductSpec(1.0, ACETIC_ACID_MASS - PROTON_MASS, 1.0),
    "[M+CH3COO]-": AdductSpec(1.0, ACETIC_ACID_MASS - PROTON_MASS, 1.0),
    "[M+Na-2H]-": AdductSpec(1.0, NA_MASS - 2.0 * PROTON_MASS, 1.0),
    "[M+Cl]-": AdductSpec(1.0, CL_MASS, 1.0),
    "[M+2H]2+": AdductSpec(1.0, 2.0 * PROTON_MASS, 2.0),
    "[M+H+Na]2+": AdductSpec(1.0, PROTON_MASS + NA_MASS, 2.0),
    "[M+2Na]2+": AdductSpec(1.0, 2.0 * NA_MASS, 2.0),
    "[M-2H]2-": AdductSpec(1.0, -2.0 * PROTON_MASS, 2.0),
    "[M]+": AdductSpec(1.0, -ELECTRON_MASS, 1.0),
    "[M]-": AdductSpec(1.0, ELECTRON_MASS, 1.0),
}

_NORMALIZE_RE = re.compile(r"\s+")
_MULTI_CHARGE_COUNT_RE = re.compile(r"(\d+)[A-Za-z0-9]+\]?$")


def normalize_adduct_label(adduct: str | None) -> str:
    """Padroniza rótulo de aduto (ex.: '[M + H]+' -> '[M+H]+')."""
    if not adduct or isinstance(adduct, bool) or not isinstance(adduct, str):
        return ""
    cleaned = _NORMALIZE_RE.sub("", adduct.strip())
    if not cleaned:
        return ""

    if cleaned.endswith("++") and len(cleaned) > 2:
        prefix = cleaned[:-2]
        m_num = _MULTI_CHARGE_COUNT_RE.search(prefix)
        if m_num:
            return f"{prefix}{m_num.group(1)}+"
        return f"{prefix}+"

    if cleaned.endswith("--") and len(cleaned) > 2:
        prefix = cleaned[:-2]
        m_num = _MULTI_CHARGE_COUNT_RE.search(prefix)
        if m_num:
            return f"{prefix}{m_num.group(1)}-"
        return f"{prefix}-"

    return cleaned


def get_adduct_spec(adduct: str | None, ionization_mode: str | None = None) -> AdductSpec:
    """Retorna AdductSpec conhecido ou fallback seguro baseado em ionization_mode."""
    norm = normalize_adduct_label(adduct)
    if norm in _ADDUCT_SPECS:
        return _ADDUCT_SPECS[norm]

    mode = (ionization_mode or "").strip().lower() if isinstance(ionization_mode, str) else ""
    if mode in {"negative", "neg", "-"} or norm.endswith("-"):
        return AdductSpec(1.0, -PROTON_MASS, 1.0)
    return AdductSpec(1.0, PROTON_MASS, 1.0)


def precursor_mz_to_neutral_mass(
    precursor_mz: float | None,
    adduct: str | None = None,
    ionization_mode: str | None = None,
) -> float | None:
    """Converte precursor_mz observado e aduto para a massa neutra M (Da)."""
    if precursor_mz is None or isinstance(precursor_mz, bool):
        return None
    try:
        mz = float(precursor_mz)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(mz) or mz <= 0.0:
        return None

    spec = get_adduct_spec(adduct, ionization_mode=ionization_mode)
    neutral_mass = (mz * spec.abs_charge - spec.offset) / spec.mult
    if not math.isfinite(neutral_mass) or neutral_mass <= 0.0:
        return None
    return float(neutral_mass)


def ppm_mass_window(target_mass: float, ppm: float) -> tuple[float, float]:
    """Retorna (min_mass, max_mass) para uma tolerância relativa em partes por milhão."""
    if isinstance(target_mass, bool) or not math.isfinite(target_mass) or target_mass <= 0.0:
        raise ValueError("target_mass deve ser finito e positivo.")
    if isinstance(ppm, bool) or not math.isfinite(ppm) or ppm < 0.0:
        raise ValueError("ppm deve ser finito e não negativo.")
    delta = target_mass * (ppm * 1e-6)
    return (target_mass - delta, target_mass + delta)


def mass_error_ppm(candidate_mass: float, target_mass: float) -> float:
    """Calcula erro relativo absoluto em ppm entre massa candidata e massa alvo."""
    if (
        isinstance(target_mass, bool)
        or not math.isfinite(target_mass)
        or target_mass <= 0.0
    ):
        return float("inf")
    if isinstance(candidate_mass, bool) or not math.isfinite(candidate_mass):
        return float("inf")
    return abs(candidate_mass - target_mass) / target_mass * 1e6