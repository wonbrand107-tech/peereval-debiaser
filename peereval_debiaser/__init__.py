"""peereval_debiaser: Bias-decomposed hypergraph ranking and spectral/homophily diagnostics.

Implements all 8 peer-evaluation estimators (`RC-Raw`, `RC-Mask`, `MLE-Mask`, `HodgeRank`,
`PeerEval-PRD`, `BD-MLE`, `Matrix-BD-MLE`, `BD-MLE+Pos`) and Theorems 1-4 structural
diagnostics (`R_bias^mask`, `tau_c`, `beta_crit`, `phi_block`, `gamma_c`, Theorem 1(b)
identifiability rank check, and structured JSON audit reports).

Reference archive: https://doi.org/10.5281/zenodo.25691791
"""
from __future__ import annotations

from .diagnostics import (
    build_audit_report,
    check_identifiability_theorem1b,
    compute_beta_crit,
    compute_conformity_thresholds,
    compute_empirical_gamma_c,
    compute_graph_conductance,
    compute_r_bias_mask,
    compute_tau_c,
)
from .estimators import (
    ESTIMATOR_NAMES,
    BDMLEResult,
    HypergraphVoteDataset,
    aggregate_pairwise_matrices,
    bd_mle_pos_scores,
    bd_mle_scores,
    build_sbm_peer_environment,
    draw_hypergraph_outcomes,
    fit_all_estimators,
    fit_bd_mle,
    fit_bd_mle_pos,
    fit_btl_masked_mle,
    fit_matrix_bd_mle,
    hodgerank_scores,
    inter_block_inversion_rate,
    kendall_tau_score,
    matrix_bd_mle_scores,
    mle_mask_scores,
    parse_vote_records,
    peereval_prd_scores,
    rank_centrality_scores,
    rc_mask_scores,
    rc_raw_scores,
    sigmoid,
    top_k_recall,
)

__version__ = "1.0.1"
__doi__ = "10.5281/zenodo.25691791"

__all__ = [
    "__version__",
    "__doi__",
    "ESTIMATOR_NAMES",
    "BDMLEResult",
    "HypergraphVoteDataset",
    "sigmoid",
    "kendall_tau_score",
    "top_k_recall",
    "inter_block_inversion_rate",
    "aggregate_pairwise_matrices",
    "parse_vote_records",
    "rank_centrality_scores",
    "rc_raw_scores",
    "rc_mask_scores",
    "fit_btl_masked_mle",
    "mle_mask_scores",
    "hodgerank_scores",
    "peereval_prd_scores",
    "fit_bd_mle",
    "bd_mle_scores",
    "fit_matrix_bd_mle",
    "matrix_bd_mle_scores",
    "fit_bd_mle_pos",
    "bd_mle_pos_scores",
    "fit_all_estimators",
    "build_sbm_peer_environment",
    "draw_hypergraph_outcomes",
    "compute_r_bias_mask",
    "compute_tau_c",
    "compute_beta_crit",
    "compute_graph_conductance",
    "compute_conformity_thresholds",
    "compute_empirical_gamma_c",
    "check_identifiability_theorem1b",
    "build_audit_report",
]
