from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class SpectrumCleaningConfig:
    relative_floor: float
    max_peaks: int
    precursor_tolerance_da: float
    intensity_transform: str


@dataclass(frozen=True)
class RetrievalConfig:
    top_k_submission: int
    candidate_pool_size: int
    cleaning: SpectrumCleaningConfig
    raw: dict[str, Any]


def load_yaml(path: str | Path) -> dict[str, Any]:
    resolved = Path(path).expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Configuração não encontrada: {resolved}")

    with resolved.open("r", encoding="utf-8") as file:
        data = yaml.safe_load(file)

    if not isinstance(data, dict):
        raise ValueError("A configuração precisa possuir um objeto YAML na raiz.")

    return data


def load_retrieval_config(path: str | Path) -> RetrievalConfig:
    data = load_yaml(path)

    top_k = int(data["top_k_submission"])
    pool_size = int(data["candidate_pool_size"])
    cleaning_data = data["spectrum_cleaning"]

    if top_k <= 0 or top_k > 25:
        raise ValueError("top_k_submission precisa estar entre 1 e 25.")

    if pool_size < top_k:
        raise ValueError(
            "candidate_pool_size não pode ser menor que top_k_submission."
        )

    cleaning = SpectrumCleaningConfig(
        relative_floor=float(cleaning_data["relative_floor"]),
        max_peaks=int(cleaning_data["max_peaks"]),
        precursor_tolerance_da=float(
            cleaning_data["precursor_tolerance_da"]
        ),
        intensity_transform=str(cleaning_data["intensity_transform"]),
    )

    return RetrievalConfig(
        top_k_submission=top_k,
        candidate_pool_size=pool_size,
        cleaning=cleaning,
        raw=data,
    )