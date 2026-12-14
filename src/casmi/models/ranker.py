from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.exceptions import NotFittedError


@dataclass
class CandidateRanker:
    """Ranqueador tabular de candidatos baseado em HistGradientBoostingClassifier."""

    feature_names: list[str]
    model: HistGradientBoostingClassifier

    def __post_init__(self) -> None:
        cleaned = [str(name).strip() for name in self.feature_names if str(name).strip()]
        if not cleaned:
            raise ValueError("feature_names deve conter pelo menos uma feature válida.")
        if len(set(cleaned)) != len(cleaned):
            raise ValueError("feature_names não pode conter nomes duplicados.")
        self.feature_names = cleaned

    @classmethod
    def create(
        cls,
        feature_names: list[str],
        *,
        learning_rate: float = 0.05,
        max_iter: int = 300,
        max_leaf_nodes: int = 31,
        min_samples_leaf: int = 20,
        l2_regularization: float = 1.0,
        random_state: int = 42,
    ) -> "CandidateRanker":
        model = HistGradientBoostingClassifier(
            learning_rate=learning_rate,
            max_iter=max_iter,
            max_leaf_nodes=max_leaf_nodes,
            min_samples_leaf=min_samples_leaf,
            l2_regularization=l2_regularization,
            random_state=random_state,
        )
        return cls(
            feature_names=list(feature_names),
            model=model,
        )

    def is_fitted(self) -> bool:
        return getattr(self.model, "classes_", None) is not None

    def _matrix(self, frame: pd.DataFrame) -> np.ndarray:
        if not isinstance(frame, pd.DataFrame) or frame.empty:
            raise ValueError("DataFrame vazio.")

        missing = [name for name in self.feature_names if name not in frame.columns]
        if missing:
            raise ValueError(f"Features ausentes: {missing}")

        numeric_frame = (
            frame[self.feature_names]
            .apply(pd.to_numeric, errors="coerce")
            .replace([np.inf, -np.inf], np.nan)
            .fillna(0.0)
        )
        return numeric_frame.to_numpy(dtype=np.float32)

    def fit(
        self,
        frame: pd.DataFrame,
        *,
        target_column: str = "is_correct",
    ) -> "CandidateRanker":
        if not isinstance(frame, pd.DataFrame) or frame.empty:
            raise ValueError("Frame vazio.")
        if target_column not in frame.columns:
            raise ValueError(f"Alvo ausente: {target_column}")

        raw_target = pd.to_numeric(frame[target_column], errors="coerce").to_numpy()
        if not np.isfinite(raw_target).all():
            raise ValueError("A coluna alvo contém valores nulos, não numéricos ou infinitos.")

        target = raw_target.astype(np.int8)
        unique_classes = set(np.unique(target).tolist())
        if len(unique_classes) < 2:
            raise ValueError("O treinamento requer exemplos positivos e negativos.")
        if not unique_classes.issubset({0, 1}):
            raise ValueError(f"Valores de alvo inválidos para classificação binária: {sorted(unique_classes)}")

        matrix = self._matrix(frame)
        self.model.fit(matrix, target)
        return self

    def predict_scores(self, frame: pd.DataFrame) -> np.ndarray:
        if not self.is_fitted():
            raise NotFittedError("CandidateRanker não foi treinado.")

        matrix = self._matrix(frame)
        probabilities = self.model.predict_proba(matrix)
        if probabilities.shape[1] == 1:
            return np.zeros(matrix.shape[0], dtype=np.float64)

        return np.asarray(probabilities[:, 1], dtype=np.float64)

    def feature_importances(self) -> pd.DataFrame:
        if not self.is_fitted():
            raise NotFittedError("CandidateRanker não foi treinado.")

        if not hasattr(self.model, "feature_importances_"):
            return pd.DataFrame(
                {
                    "feature": self.feature_names,
                    "importance": np.full(len(self.feature_names), np.nan, dtype=np.float64),
                }
            )

        importances = np.asarray(self.model.feature_importances_, dtype=np.float64)
        if len(importances) != len(self.feature_names):
            raise ValueError(
                f"Quantidade de importâncias ({len(importances)}) difere de feature_names ({len(self.feature_names)})."
            )

        return pd.DataFrame(
            {
                "feature": self.feature_names,
                "importance": importances,
            }
        ).sort_values("importance", ascending=False, kind="mergesort").reset_index(drop=True)

    def save(self, path: str | Path) -> None:
        resolved = Path(path)
        resolved.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "feature_names": list(self.feature_names),
            "model": self.model,
        }
        joblib.dump(payload, resolved)

    @classmethod
    def load(cls, path: str | Path) -> "CandidateRanker":
        resolved = Path(path)
        if not resolved.is_file():
            raise FileNotFoundError(f"Arquivo de modelo não encontrado: {resolved}")

        payload = joblib.load(resolved)
        if not isinstance(payload, dict) or "feature_names" not in payload or "model" not in payload:
            raise ValueError("Payload inválido ao carregar CandidateRanker.")

        return cls(
            feature_names=list(payload["feature_names"]),
            model=payload["model"],
        )