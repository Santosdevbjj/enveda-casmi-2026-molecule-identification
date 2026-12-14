from __future__ import annotations

import math
import numpy as np

from casmi.candidate_features import (
    ENHANCED_FEATURE_NAMES,
    FEATURE_NAMES,
    build_candidate_features,
    build_enhanced_candidate_features,
    build_feature_matrix,
)
from casmi.ranker import CandidateRanker, rrf_score_from_rank


def test_rrf_score_from_rank_monotonic_and_safe() -> None:
    s1 = rrf_score_from_rank(1, offset=3.0)
    s2 = rrf_score_from_rank(2, offset=3.0)
    s10 = rrf_score_from_rank(10, offset=3.0)

    assert math.isclose(s1, 0.25, rel_tol=1e-9)
    assert math.isclose(s2, 0.20, rel_tol=1e-9)
    assert s1 > s2 > s10 > 0.0

    assert rrf_score_from_rank(0, offset=3.0) == 0.0
    assert rrf_score_from_rank(-2, offset=3.0) == 0.0
    assert rrf_score_from_rank(float("nan"), offset=3.0) == 0.0


def test_rerank_candidates_empty_and_respects_top_k() -> None:
    ranker = CandidateRanker()
    assert ranker.rerank_candidates([], top_k=25) == []

    candidates = [
        {"inchikey14": f"KEY{i:011d}", "score": 1.0 - i * 0.05, "candidate_rank": float(i + 1)}
        for i in range(10)
    ]
    ranked = ranker.rerank_candidates(candidates, use_rrf=True, use_rank1_gate=True, top_k=4)
    assert len(ranked) == 4
    assert [c["candidate_rank"] for c in ranked] == [1.0, 2.0, 3.0, 4.0]


def test_rank1_gate_protects_strong_leader_against_moderate_challenger() -> None:
    ranker = CandidateRanker(
        rrf_offset=3.0,
        w_top=0.25,
        w_mid=0.75,
        top_protection_min_score=0.80,
    )

    candidates = [
        {
            "inchikey14": "LEADER_STRONG_01",
            "score": 0.92,
            "cosine_score": 0.92,
            "candidate_rank": 1.0,
            "neural_score": 0.65,
        },
        {
            "inchikey14": "CHALLENGER_MOD_2",
            "score": 0.55,
            "cosine_score": 0.55,
            "candidate_rank": 2.0,
            "neural_score": 0.68,
        },
    ]

    ranked_gated = ranker.rerank_candidates(
        candidates,
        use_rrf=True,
        use_rank1_gate=True,
        top_k=2,
    )
    assert ranked_gated[0]["inchikey14"] == "LEADER_STRONG_01"


def test_rank1_gate_allows_strong_challenger_when_margin_is_large() -> None:
    ranker = CandidateRanker(
        rrf_offset=3.0,
        w_top=0.25,
        w_mid=0.75,
        top_protection_min_score=0.80,
    )

    candidates = [
        {
            "inchikey14": "LEADER_BASE_0001",
            "score": 0.85,
            "cosine_score": 0.85,
            "candidate_rank": 1.0,
            "neural_score": 0.30,
        },
        {
            "inchikey14": "CHALLENGER_STRONG",
            "score": 0.40,
            "cosine_score": 0.40,
            "candidate_rank": 2.0,
            "neural_score": 0.90,
        },
    ]

    ranked = ranker.rerank_candidates(
        candidates,
        use_rrf=True,
        use_rank1_gate=True,
        top_k=2,
    )
    assert ranked[0]["inchikey14"] == "CHALLENGER_STRONG"


def test_rerank_without_rrf_uses_neural_scores() -> None:
    ranker = CandidateRanker()
    candidates = [
        {"inchikey14": "CAND_00000000001", "score": 0.90, "candidate_rank": 1.0, "neural_score": 0.20},
        {"inchikey14": "CAND_00000000002", "score": 0.30, "candidate_rank": 2.0, "neural_score": 0.80},
    ]
    ranked = ranker.rerank_candidates(candidates, use_rrf=False, use_rank1_gate=False, top_k=2)
    assert ranked[0]["inchikey14"] == "CAND_00000000002"


def test_build_enhanced_candidate_features_and_matrix() -> None:
    cand = {
        "inchikey14": "TESTKEY1234567",
        "formula": "C8H10N4O2",
        "mass_error_ppm": -3.5,
        "mass_score": 0.90,
        "cosine_score": 0.88,
        "spectral_entropy": 1.4,
        "support_count": 2.0,
        "support_ratio": 0.5,
        "query_spectra": 4.0,
        "candidate_rank": 1.0,
        "direct": 1.0,
        "source_scores": {"best_score": 0.9, "mean_score": 0.85},
        "source_ranks": {"best_spectrum_rank": 1.0},
    }

    base_feats = build_candidate_features(cand)
    assert set(base_feats.keys()) == set(FEATURE_NAMES)

    enh_feats = build_enhanced_candidate_features(cand, query_formula="C8H10N4O2")
    assert set(enh_feats.keys()) == set(ENHANCED_FEATURE_NAMES)
    assert math.isclose(enh_feats["abs_mass_error_ppm"], 3.5, rel_tol=1e-9)
    assert enh_feats["has_direct_evidence"] == 1.0
    assert enh_feats["formula_match"] == 1.0
    assert enh_feats["source_count"] == 3.0

    enh_mismatch = build_enhanced_candidate_features(cand, query_formula="C6H12O6")
    assert enh_mismatch["formula_match"] == 0.0

    X_base, cols_base = build_feature_matrix([cand], enhanced=False)
    assert X_base.shape == (1, len(FEATURE_NAMES))
    assert cols_base == list(FEATURE_NAMES)
    assert np.isfinite(X_base).all()

    X_enh, cols_enh = build_feature_matrix([cand], enhanced=True, query_formula="C8H10N4O2")
    assert X_enh.shape == (1, len(ENHANCED_FEATURE_NAMES))
    assert cols_enh == list(ENHANCED_FEATURE_NAMES)
    assert np.isfinite(X_enh).all()