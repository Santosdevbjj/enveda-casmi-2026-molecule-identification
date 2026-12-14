from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.exceptions import NotFittedError


def rrf_score_from_rank(rank: float, offset: float = 3.0) -> float:
    """Calcula pontuação RRF (1 / (offset + rank)) para ranks positivos (1-based)."""
    if isinstance(rank, (bool, np.bool_)):
        return 0.0
    try:
        r = float(rank)
        k = float(offset)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(r) or not math.isfinite(k) or r <= 0.0 or (k + r) <= 0.0:
        return 0.0
    return 1.0 / (k + r)


def _extract_candidate_key(candidate: Any, index: int) -> str:
    """Extrai identificador molecular (inchikey14/smiles/id) para agregação."""
    for attr in ("inchikey14", "candidate_id", "id", "smiles", "normalized_smiles"):
        if isinstance(candidate, dict):
            val = candidate.get(attr)
        else:
            val = getattr(candidate, attr, None)
        if val is not None and str(val).strip():
            return str(val).strip()
    return f"__idx_{index}"


def _extract_float(candidate: Any, field: str, default: float = 0.0) -> float:
    """Recupera float finito de atributo, dicionário ou sub-dicionários comuns."""
    val: Any = None
    if isinstance(candidate, dict):
        val = candidate.get(field, default)
    else:
        if hasattr(candidate, field):
            val = getattr(candidate, field)
        else:
            for mapping_name in ("features", "source_scores", "source_ranks"):
                mapping = getattr(candidate, mapping_name, None)
                if isinstance(mapping, dict) and field in mapping:
                    val = mapping[field]
                    break
    if val is None or isinstance(val, (bool, np.bool_)):
        return float(default)
    try:
        num = float(val)
    except (TypeError, ValueError):
        return float(default)
    return float(num) if math.isfinite(num) else float(default)


def _set_candidate_score(candidate: Any, field: str, value: float) -> None:
    """Atualiza score no candidato (dict ou objeto) de forma segura."""
    if isinstance(candidate, dict):
        candidate[field] = float(value)
    else:
        setattr(candidate, field, float(value))


class CandidateRanker:
    """
    Ranqueador de candidatos moleculares baseado em HistGradientBoostingClassifier,
    com suporte opcional a fusão RRF e regra de consenso/gate para o Rank 1.
    """

    def __init__(
        self,
        learning_rate: float = 0.05,
        max_iter: int = 300,
        max_leaf_nodes: int = 31,
        min_samples_leaf: int = 20,
        random_state: int = 42,
        rrf_offset: float = 3.0,
        rrf_weight: float = 0.5,
        ml_weight: float = 0.5,
        w_top: float = 0.25,
        w_mid: float = 0.75,
        top_protection_min_score: float = 0.80,
    ) -> None:
        self.rrf_offset = float(rrf_offset)
        self.rrf_weight = float(rrf_weight)
        self.ml_weight = float(ml_weight)
        self.w_top = float(w_top)
        self.w_mid = float(w_mid)
        self.top_protection_min_score = float(top_protection_min_score)

        self.model = HistGradientBoostingClassifier(
            learning_rate=learning_rate,
            max_iter=max_iter,
            max_leaf_nodes=max_leaf_nodes,
            min_samples_leaf=min_samples_leaf,
            random_state=random_state,
        )

    def _prepare_X(self, X: Any) -> np.ndarray:
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
            raise ValueError("X deve ser uma matriz bidimensional não vazia.")
        # HistGradientBoosting aceita NaN nativamente, mas convertemos ±inf para NaN
        if not np.isfinite(arr).all():
            arr = np.where(np.isfinite(arr), arr, np.nan)
        return arr

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> "CandidateRanker":
        X_clean = self._prepare_X(X)
        y_arr = np.asarray(y)
        if y_arr.ndim != 1 or len(y_arr) != X_clean.shape[0]:
            raise ValueError("y deve ser um vetor unidimensional com o mesmo número de linhas de X.")
        if sample_weight is not None:
            self.model.fit(X_clean, y_arr, sample_weight=np.asarray(sample_weight, dtype=np.float64))
        else:
            self.model.fit(X_clean, y_arr)
        return self

    def predict(self, X: Any) -> np.ndarray:
        X_clean = self._prepare_X(X)
        try:
            proba = self.model.predict_proba(X_clean)
        except NotFittedError:
            return np.zeros(X_clean.shape[0], dtype=np.float64)
        if proba.shape[1] == 1:
            return np.zeros(X_clean.shape[0], dtype=np.float64)
        return np.asarray(proba[:, 1], dtype=np.float64)

    def compute_rrf_scores(self, candidates: list[Any]) -> np.ndarray:
        """
        Calcula score RRF a partir do rank atual/inicial e eventuais ranks por fonte.
        """
        n = len(candidates)
        if n == 0:
            return np.empty(0, dtype=np.float64)

        scores = np.zeros(n, dtype=np.float64)
        for idx, cand in enumerate(candidates):
            rank = _extract_float(cand, "candidate_rank", default=-1.0)
            if rank <= 0.0:
                rank = _extract_float(cand, "initial_rank", default=-1.0)
            if rank <= 0.0:
                rank = float(idx + 1)

            base_rrf = rrf_score_from_rank(rank, offset=self.rrf_offset)

            source_ranks = getattr(cand, "source_ranks", None)
            if isinstance(cand, dict) and isinstance(cand.get("source_ranks"), dict):
                source_ranks = cand["source_ranks"]

            extra_rrf = 0.0
            extra_count = 0
            if isinstance(source_ranks, dict):
                for s_rank in source_ranks.values():
                    if isinstance(s_rank, (int, float)) and not isinstance(s_rank, bool) and s_rank > 0:
                        extra_rrf += rrf_score_from_rank(float(s_rank), offset=self.rrf_offset)
                        extra_count += 1

            scores[idx] = (base_rrf + extra_rrf) / float(1 + extra_count)

        return scores

    def rerank_candidates(
        self,
        candidates: list[Any],
        X: Any | None = None,
        use_rrf: bool = True,
        use_rank1_gate: bool = True,
        top_k: int | None = None,
    ) -> list[Any]:
        """
        Reordena candidatos combinando score neural, RRF e proteção condicional do Rank 1.

        A proteção do Rank 1 só bloqueia troca imediata se o líder atual tiver evidência
        forte (score base/consenso alto) e não houver forte acordo do modelo neural.
        """
        if not candidates:
            return []

        if top_k is not None and top_k <= 0:
            raise ValueError("top_k deve ser positivo quando informado.")

        working_candidates = [dict(c) if isinstance(c, dict) else c for c in candidates]
        n = len(working_candidates)

        if X is not None:
            X_clean = self._prepare_X(X)
            if X_clean.shape[0] != n:
                raise ValueError(
                    f"Número de linhas de X ({X_clean.shape[0]}) difere de len(candidates) ({n})."
                )
            neural_scores = self.predict(X_clean)
        else:
            neural_scores = np.array(
                [
                    _extract_float(c, "neural_score", default=_extract_float(c, "score", 0.0))
                    for c in working_candidates
                ],
                dtype=np.float64,
            )

        for cand in working_candidates:
            existing_ret = _extract_float(cand, "retrieval_score", default=math.nan)
            if math.isfinite(existing_ret):
                base_ret = existing_ret
            else:
                base_ret = _extract_float(cand, "score", default=0.0)
            _set_candidate_score(cand, "retrieval_score", base_ret)

        if use_rrf:
            rrf_scores = self.compute_rrf_scores(working_candidates)
            order_neural = np.argsort(-neural_scores, kind="mergesort")
            neural_ranks = np.empty(n, dtype=np.float64)
            neural_ranks[order_neural] = np.arange(1, n + 1, dtype=np.float64)
            neural_rrf = np.array(
                [rrf_score_from_rank(r, offset=self.rrf_offset) for r in neural_ranks],
                dtype=np.float64,
            )
            combined = self.rrf_weight * rrf_scores + self.ml_weight * neural_rrf
        else:
            rrf_scores = np.zeros(n, dtype=np.float64)
            combined = self.ml_weight * neural_scores if X is not None else neural_scores.copy()

        current_leader_idx = int(np.argmax(rrf_scores if use_rrf else combined))
        best_neural_idx = int(np.argmax(neural_scores))
        leader_base_score = max(
            _extract_float(working_candidates[current_leader_idx], "retrieval_score", 0.0),
            _extract_float(working_candidates[current_leader_idx], "score", 0.0),
            _extract_float(working_candidates[current_leader_idx], "cosine_score", 0.0),
        )

        if use_rrf and n > 1:
            adjusted = combined.copy()
            challenger_idx = int(np.argmax(combined))

            if challenger_idx == current_leader_idx and best_neural_idx != current_leader_idx:
                challenger_idx = best_neural_idx

            if challenger_idx != current_leader_idx and use_rank1_gate:
                leader_is_strong = leader_base_score >= self.top_protection_min_score
                challenger_neural = float(neural_scores[challenger_idx])
                leader_neural = float(neural_scores[current_leader_idx])
                strong_override = (
                    challenger_neural > leader_neural + 0.15
                    and challenger_neural >= 0.70
                )

                if leader_is_strong and not strong_override:
                    adjusted[current_leader_idx] = max(
                        float(adjusted[current_leader_idx]) + self.w_top * 0.25,
                        float(adjusted[challenger_idx]) + 1e-4,
                    )
                    adjusted[challenger_idx] = min(
                        float(adjusted[challenger_idx]) - self.w_mid * 0.15,
                        float(adjusted[current_leader_idx]) - 1e-4,
                    )
                elif not leader_is_strong or strong_override:
                    gap = max(
                        0.0,
                        float(adjusted[current_leader_idx] - adjusted[challenger_idx]),
                    )
                    adjusted[challenger_idx] += gap + max(self.w_mid * 0.05, 1e-3)

            combined = adjusted

        for i, cand in enumerate(working_candidates):
            _set_candidate_score(cand, "neural_score", float(neural_scores[i]))
            _set_candidate_score(cand, "ranker_score", float(combined[i]))

        ranked_indices = np.argsort(
            [-float(combined[i]) for i in range(n)],
            kind="mergesort",
        )

        seen_keys: set[str] = set()
        result: list[Any] = []
        for idx in ranked_indices:
            cand = working_candidates[int(idx)]
            key = _extract_candidate_key(cand, int(idx))
            if key in seen_keys:
                continue
            seen_keys.add(key)
            _set_candidate_score(cand, "candidate_rank", float(len(result) + 1))
            result.append(cand)
            if top_k is not None and len(result) >= top_k:
                break

        return result

    def save(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "model": self.model,
            "rrf_offset": self.rrf_offset,
            "rrf_weight": self.rrf_weight,
            "ml_weight": self.ml_weight,
            "w_top": self.w_top,
            "w_mid": self.w_mid,
            "top_protection_min_score": self.top_protection_min_score,
        }
        joblib.dump(payload, target)

    def load(self, path: str | Path) -> "CandidateRanker":
        payload = joblib.load(Path(path))
        if isinstance(payload, dict) and "model" in payload:
            self.model = payload["model"]
            self.rrf_offset = float(payload.get("rrf_offset", self.rrf_offset))
            self.rrf_weight = float(payload.get("rrf_weight", self.rrf_weight))
            self.ml_weight = float(payload.get("ml_weight", self.ml_weight))
            self.w_top = float(payload.get("w_top", self.w_top))
            self.w_mid = float(payload.get("w_mid", self.w_mid))
            self.top_protection_min_score = float(
                payload.get("top_protection_min_score", self.top_protection_min_score)
            )
        else:
            self.model = payload
        return self

    @classmethod
    def from_file(cls, path: str | Path) -> "CandidateRanker":
        return cls().load(path)