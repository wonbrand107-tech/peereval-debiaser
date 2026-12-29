"""Structural diagnostics, phase boundaries, spectral conductance, conformity thresholds,
Theorem 1(b) identifiability rank verification, and JSON audit report generation.

Reference archive: https://doi.org/10.5281/zenodo.25691791
"""
from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from .estimators import (
    HypergraphVoteDataset,
    fit_all_estimators,
    kendall_tau_score,
    parse_vote_records,
    sigmoid,
)


# ==============================================================================
# THEOREM 1(a): BIAS-TO-CONNECTIVITY RATIO R_bias^mask & CRITICAL THRESHOLDS
# ==============================================================================
def compute_r_bias_mask(
    n_a: int,
    n_b: int,
    n_total: int,
    beta: float,
    delta: float,
    tau: float,
) -> float:
    """Compute Theorem 1(a) diagonal-masked bias-to-connectivity ratio R_bias^mask(tau):

      R_bias^mask(tau) = [(n_b - 1) tanh((beta - delta)/2) - (n_a - 1) tanh((beta + delta)/2)]
                         / [(n_total - n_a - n_b) * tau * tanh(delta / 2)].

    When R_bias^mask > 1, diagonal self-masking still suffers asymptotic inter-block rank
    inversion as M -> infinity. When K = 2 (n_total == n_a + n_b) and the numerator is
    strictly positive, R_bias^mask = +inf for all tau > 0 (2-bloc impossibility).
    """
    if delta <= 0:
        raise ValueError("True quality gap delta must be strictly positive (delta > 0).")
    if tau <= 0:
        raise ValueError("Cross-block comparison ratio tau must be strictly positive (tau > 0).")
    n_neutral = int(n_total) - int(n_a) - int(n_b)
    if n_neutral < 0:
        raise ValueError("n_total must be >= n_a + n_b.")

    num = (n_b - 1) * math.tanh((beta - delta) / 2.0) - (n_a - 1) * math.tanh((beta + delta) / 2.0)
    if n_neutral == 0:
        return math.inf if num > 0.0 else (-math.inf if num < 0.0 else 0.0)
    den = n_neutral * tau * math.tanh(delta / 2.0)
    return float(num / den)


def compute_tau_c(
    n_a: int,
    n_b: int,
    n_total: int,
    beta: float,
    delta: float,
) -> float:
    """Compute exact critical cross-block ratio tau_c where R_bias^mask(tau_c) = 1.

    Returns:
      - 0.0 if residual partisan bias numerator <= 0 (always recoverable for any tau > 0),
      - +inf if n_total == n_a + n_b (K = 2 impossibility) and numerator > 0,
      - exact finite tau_c > 0 otherwise.
    """
    if delta <= 0:
        raise ValueError("True quality gap delta must be strictly positive (delta > 0).")
    n_neutral = int(n_total) - int(n_a) - int(n_b)
    if n_neutral < 0:
        raise ValueError("n_total must be >= n_a + n_b.")

    num = (n_b - 1) * math.tanh((beta - delta) / 2.0) - (n_a - 1) * math.tanh((beta + delta) / 2.0)
    if num <= 0.0:
        return 0.0
    if n_neutral == 0:
        return math.inf
    den = n_neutral * math.tanh(delta / 2.0)
    return float(num / den)


def compute_beta_crit(
    n_a: int,
    n_b: int,
    n_total: int,
    delta: float,
    tau: float,
) -> float:
    """Solve for critical block homophily beta_crit >= 0 at which R_bias^mask(tau) = 1.

    For singleton minority n_a = 1, reduces to closed form:
      beta_crit = delta + 2 * atanh(min(1, [(n_total - 1 - n_b) * tau * tanh(delta/2)] / (n_b - 1))).
    For general 1 <= n_a < n_b, solved via monotone bisection to 1e-12 precision.
    """
    if n_b <= n_a or n_b <= 1:
        return math.inf
    n_neutral = int(n_total) - int(n_a) - int(n_b)
    target = n_neutral * tau * math.tanh(delta / 2.0)

    if n_a == 1:
        rhs = target / float(n_b - 1)
        if rhs >= 1.0:
            return math.inf
        return float(delta + 2.0 * math.atanh(max(-0.999999999, rhs)))

    # Limit as beta -> +inf of numerator is (n_b - 1) - (n_a - 1) = n_b - n_a
    if target >= float(n_b - n_a):
        return math.inf

    def f_gap(b: float) -> float:
        return (n_b - 1) * math.tanh((b - delta) / 2.0) - (n_a - 1) * math.tanh((b + delta) / 2.0) - target

    lo, hi = 0.0, max(10.0, delta + 20.0)
    if f_gap(lo) >= 0.0:
        return 0.0
    while f_gap(hi) < 0.0 and hi < 200.0:
        hi *= 2.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if f_gap(mid) >= 0.0:
            hi = mid
        else:
            lo = mid
    return float(0.5 * (lo + hi))


# ==============================================================================
# GRAPH CONDUCTANCE phi_block & LAPLACIAN SPECTRAL GAPS
# ==============================================================================
def compute_graph_conductance(W: np.ndarray, block_ids: np.ndarray) -> dict[str, Any]:
    """Compute algebraic connectivity lambda_2(L_W), normalized Laplacian gap lambda_2(L_norm),
    exact cross-block conductance phi_block, connectivity status, and empirical cross/within density ratio tau."""
    W_sym = 0.5 * (np.asarray(W, dtype=np.float64) + np.asarray(W, dtype=np.float64).T)
    np.fill_diagonal(W_sym, 0.0)
    n = W_sym.shape[0]
    c = np.asarray(block_ids, dtype=np.int32)

    if n <= 1:
        return {
            "lambda2_L": 0.0,
            "lambda2_L_norm": 0.0,
            "phi_block": 0.0,
            "total_weight": 0.0,
            "is_connected": True,
            "n_connected_components": n,
            "empirical_tau_ratio": 0.0,
        }

    n_comp, _ = connected_components(csr_matrix(W_sym > 0), directed=False)
    is_conn = bool(n_comp == 1)

    d = W_sym.sum(axis=1)
    L = np.diag(d) - W_sym
    eigs_L = np.sort(np.linalg.eigvalsh(L))
    lam2_L = float(max(0.0, eigs_L[1]))

    inv_sqrt_d = np.where(d > 1e-12, 1.0 / np.sqrt(np.maximum(d, 1e-12)), 0.0)
    L_norm = np.eye(n) - (inv_sqrt_d[:, None] * W_sym * inv_sqrt_d[None, :])
    eigs_norm = np.sort(np.linalg.eigvalsh(L_norm))
    lam2_norm = float(max(0.0, eigs_norm[1]))

    blocks = sorted(set(int(x) for x in c))
    K = len(blocks)
    vol_total = float(np.sum(d))
    block_masks = [c == b for b in blocks]
    block_sizes = [int(np.sum(m)) for m in block_masks]
    block_vols = [float(np.sum(d[m])) for m in block_masks]

    W_block = np.zeros((K, K), dtype=np.float64)
    within_w = 0.0
    cross_w = 0.0
    for a in range(K):
        within_w += 0.5 * float(np.sum(W_sym[block_masks[a]][:, block_masks[a]]))
        for b in range(K):
            if a != b:
                w_ab = float(np.sum(W_sym[block_masks[a]][:, block_masks[b]]))
                W_block[a, b] = w_ab
                if a < b:
                    cross_w += w_ab

    n_within_pairs = sum(sz * (sz - 1) // 2 for sz in block_sizes)
    n_total_pairs = n * (n - 1) // 2
    n_cross_pairs = n_total_pairs - n_within_pairs
    mean_w_in = within_w / float(max(1, n_within_pairs)) if n_within_pairs > 0 else 0.0
    mean_w_out = cross_w / float(max(1, n_cross_pairs)) if n_cross_pairs > 0 else 0.0
    tau_emp = (mean_w_out / mean_w_in) if mean_w_in > 1e-12 else (math.inf if mean_w_out > 0 else 0.0)

    if K <= 1 or vol_total <= 1e-12:
        min_phi = 0.0
    elif K <= 16:
        min_phi = 1.0
        for bits in range(1, (1 << K) - 1):
            S = [a for a in range(K) if (bits >> a) & 1]
            Sc = [b for b in range(K) if not ((bits >> b) & 1)]
            vol_S = sum(block_vols[a] for a in S)
            denom = min(vol_S, vol_total - vol_S)
            if denom <= 1e-12:
                min_phi = 0.0
                break
            cut_S = sum(W_block[a, b] for a in S for b in Sc)
            phi_S = cut_S / denom
            if phi_S < min_phi:
                min_phi = phi_S
    else:
        # Fiedler sweep cut over quotient block graph for large K > 16
        d_blk = np.array(block_vols, dtype=np.float64)
        inv_s = np.where(d_blk > 1e-12, 1.0 / np.sqrt(np.maximum(d_blk, 1e-12)), 0.0)
        L_blk = np.eye(K) - (inv_s[:, None] * W_block * inv_s[None, :])
        _, vecs = np.linalg.eigh(L_blk)
        order = np.argsort(vecs[:, 1] * inv_s)
        min_phi = 1.0
        for cut_idx in range(1, K):
            S = order[:cut_idx].tolist()
            Sc = order[cut_idx:].tolist()
            vol_S = sum(block_vols[a] for a in S)
            denom = min(vol_S, vol_total - vol_S)
            if denom <= 1e-12:
                min_phi = 0.0
                break
            cut_S = float(np.sum(W_block[np.ix_(S, Sc)]))
            min_phi = min(min_phi, cut_S / denom)

    return {
        "lambda2_L": round(lam2_L, 4),
        "lambda2_L_norm": round(lam2_norm, 4),
        "phi_block": round(float(min_phi), 4),
        "total_weight": round(vol_total / 2.0, 4),
        "within_block_weight": round(within_w, 4),
        "cross_block_weight": round(cross_w, 4),
        "empirical_tau_ratio": round(float(tau_emp), 4) if math.isfinite(tau_emp) else None,
        "is_connected": is_conn,
        "n_connected_components": int(n_comp),
    }


# ==============================================================================
# THEOREM 4: PECORA-CARROLL CONFORMITY BIFURCATION THRESHOLDS gamma_{c,0}
# ==============================================================================
def compute_conformity_thresholds(
    K: int,
    m_b: int,
    p_in: float,
    tau: float,
    beta: float,
) -> dict[str, float]:
    """Compute Theorem 4 exact Pecora-Carroll Jacobian eigenmodes and pitchfork threshold gamma_{c,0}
    on a symmetric K-block masked peer-evaluation hypergraph of block size m_b."""
    if K < 2 or m_b < 2:
        raise ValueError("Theorem 4 symmetric block decomposition requires K >= 2 and m_b >= 2.")
    p_out = p_in * tau
    W_in = (m_b - 2) * (p_in ** 2) + (K - 1) * m_b * (p_out ** 2)
    W_out = 2.0 * (m_b - 1) * p_in * p_out + (K - 2) * m_b * (p_out ** 2)

    den_xi = 2.0 * (m_b - 1) * tau + (K - 2) * m_b * (tau ** 2)
    xi_tau = ((K - 2) * m_b * (tau ** 2)) / den_xi if den_xi > 0 else 0.0
    sech2 = 1.0 / (math.cosh(beta / 2.0) ** 2)
    kappa_tilde = (1.0 - xi_tau) * sech2 + xi_tau
    phi_lap = ((K - 1) * W_out) / (W_in + (K - 1) * W_out)

    unit_mu_in = 1.0 - phi_lap * (1.0 - kappa_tilde)
    unit_mu_block = kappa_tilde
    gamma_c0 = 1.0 / unit_mu_in
    gamma_c_block = 1.0 / unit_mu_block

    return {
        "phi_lap": round(phi_lap, 6),
        "xi_third_party_share": round(xi_tau, 6),
        "kappa_tilde_out": round(kappa_tilde, 6),
        "unit_eigenvalue_within_mode": round(unit_mu_in, 6),
        "unit_eigenvalue_block_mode": round(unit_mu_block, 6),
        "gamma_c0": round(gamma_c0, 4),
        "gamma_c_block": round(gamma_c_block, 4),
    }


def compute_empirical_gamma_c(
    W: np.ndarray,
    block_ids: np.ndarray,
    Wb_list: list[np.ndarray],
    beta: float,
) -> float:
    """Compute numerical Jacobian pitchfork conformity threshold gamma_{c,0} = 1 / rho(DF_RC(0)|_{1^perp})
    for an arbitrary masked peer-evaluation graph and block-specific weight decomposition."""
    n = W.shape[0]
    c = np.asarray(block_ids, dtype=np.int32)
    d_max = float(np.max(W.sum(axis=1))) * 1.05 + 1e-9

    def pop_F_zero(m_vec: np.ndarray) -> np.ndarray:
        dm = m_vec[:, None] - m_vec[None, :]
        P_win = np.zeros((n, n), dtype=np.float64)
        for bk, Wb in enumerate(Wb_list):
            s_hom = (bk == c[:, None]).astype(np.float64) - (bk == c[None, :]).astype(np.float64)
            P_win += Wb * sigmoid(beta * s_hom + dm)
        P_win = np.divide(P_win, W, out=np.full_like(P_win, 0.5), where=W > 0)
        Q = (W / d_max) * P_win.T
        np.fill_diagonal(Q, 1.0 - Q.sum(axis=1))
        pi = np.full(n, 1.0 / n, dtype=np.float64)
        for _ in range(120):
            pi_n = pi @ Q
            if float(np.max(np.abs(pi_n - pi))) < 1e-12:
                pi = pi_n
                break
            pi = pi_n
        pi = np.maximum(pi, 1e-15) / np.sum(pi)
        lpi = np.log(pi) - np.mean(np.log(pi))
        u = np.tanh(lpi)
        return u - np.mean(u)

    eps = 1e-6
    J = np.zeros((n, n), dtype=np.float64)
    for col in range(n):
        e = np.zeros(n, dtype=np.float64)
        e[col] = eps
        J[:, col] = (pop_F_zero(e) - pop_F_zero(-e)) / (2.0 * eps)
    P_perp = np.eye(n) - np.ones((n, n)) / n
    mu_max = float(np.max(np.real(np.linalg.eigvals(P_perp @ J @ P_perp))))
    return float(1.0 / mu_max) if mu_max > 1e-12 else math.inf


# ==============================================================================
# THEOREM 1(b): HYPERGRAPH IDENTIFIABILITY RANK CHECK (WITH AND WITHOUT BETA)
# ==============================================================================
def check_identifiability_theorem1b(
    tr_i: np.ndarray,
    tr_j: np.ndarray,
    tr_k: np.ndarray,
    c_candidates: np.ndarray,
    n_models: int | None = None,
    c_judges: np.ndarray | None = None,
    judge_self_candidate: np.ndarray | None = None,
    s_pos: np.ndarray | None = None,
    include_pos: bool = False,
    peer_only: bool = False,
    active_alpha_only: bool = False,
    nonself_homophily: bool = False,
    tol: float = 1e-9,
) -> dict[str, Any]:
    """Verify Theorem 1(b) necessary and sufficient hypergraph identifiability conditions
    by checking graph connectivity, self-evaluation support, singleton/coboundary degeneracy,
    and exact SVD numerical rank of the design matrix WITH and WITHOUT beta."""
    ti = np.asarray(tr_i, dtype=np.int32)
    tj = np.asarray(tr_j, dtype=np.int32)
    tk = np.asarray(tr_k, dtype=np.int32)
    c_cand = np.asarray(c_candidates, dtype=np.int32)
    n = len(c_cand) if n_models is None else int(n_models)
    c_judg = c_cand if c_judges is None else np.asarray(c_judges, dtype=np.int32)
    n_judges = len(c_judg)

    if judge_self_candidate is None:
        self_map = np.arange(n, dtype=np.int32) if n_judges == n else np.full(n_judges, -1, dtype=np.int32)
    else:
        self_map = np.asarray(judge_self_candidate, dtype=np.int32)

    m_rows = len(ti)
    sc_row = self_map[tk]
    self_i = ((sc_row >= 0) & (ti == sc_row)).astype(np.float64)
    self_j = ((sc_row >= 0) & (tj == sc_row)).astype(np.float64)
    s_self = self_i - self_j

    if nonself_homophily:
        hom_i = ((c_cand[ti] == c_judg[tk]) & (self_i == 0.0)).astype(np.float64)
        hom_j = ((c_cand[tj] == c_judg[tk]) & (self_j == 0.0)).astype(np.float64)
    else:
        hom_i = (c_cand[ti] == c_judg[tk]).astype(np.float64)
        hom_j = (c_cand[tj] == c_judg[tk]).astype(np.float64)
    s_hom = hom_i - hom_j

    # Peer comparison graph connectivity (Condition 1)
    peer_mask = s_self == 0.0
    adj_all = np.zeros((n, n), dtype=np.float64)
    np.add.at(adj_all, (ti, tj), 1.0)
    np.add.at(adj_all, (tj, ti), 1.0)
    n_comp_all, _ = connected_components(csr_matrix(adj_all > 0), directed=False)

    adj_peer = np.zeros((n, n), dtype=np.float64)
    np.add.at(adj_peer, (ti[peer_mask], tj[peer_mask]), 1.0)
    np.add.at(adj_peer, (tj[peer_mask], ti[peer_mask]), 1.0)
    n_comp_peer, _ = connected_components(csr_matrix(adj_peer > 0), directed=False)

    judges_with_self = sorted(int(k) for k in range(n_judges) if np.any((tk == k) & (s_self != 0.0)))
    alpha_cols_idx = [] if peer_only else (judges_with_self if active_alpha_only else list(range(n_judges)))
    n_alpha_cols = len(alpha_cols_idx)
    alpha_col_map = {k: c_idx for c_idx, k in enumerate(alpha_cols_idx)}

    use_pos = bool(include_pos and s_pos is not None)
    s_p = np.zeros(m_rows, dtype=np.float64) if not use_pos else np.asarray(s_pos, dtype=np.float64)

    cols_without_beta = (n - 1) + n_alpha_cols + (1 if use_pos else 0)
    cols_with_beta = cols_without_beta + 1

    X_with = np.zeros((m_rows, cols_with_beta), dtype=np.float64)
    for r in range(m_rows):
        ii, jj = int(ti[r]), int(tj[r])
        if ii < n - 1:
            X_with[r, ii] += 1.0
        else:
            X_with[r, : n - 1] -= 1.0
        if jj < n - 1:
            X_with[r, jj] -= 1.0
        else:
            X_with[r, : n - 1] += 1.0
        if n_alpha_cols > 0:
            kk = int(tk[r])
            col_a = alpha_col_map.get(kk, -1)
            if col_a >= 0:
                X_with[r, (n - 1) + col_a] = s_self[r]
        X_with[r, (n - 1) + n_alpha_cols] = s_hom[r]
        if use_pos:
            X_with[r, cols_with_beta - 1] = s_p[r]

    col_beta_idx = (n - 1) + n_alpha_cols
    X_without = np.delete(X_with, col_beta_idx, axis=1)

    rk_with = int(np.linalg.matrix_rank(X_with, tol=tol)) if m_rows > 0 else 0
    rk_without = int(np.linalg.matrix_rank(X_without, tol=tol)) if m_rows > 0 else 0

    full_with = bool(rk_with == cols_with_beta)
    full_without = bool(rk_without == cols_without_beta)
    beta_id = bool(rk_with == rk_without + 1)

    n_unique_cand_blocks = len(set(int(b) for b in c_cand))
    singleton_blocks = bool(
        n_unique_cand_blocks == n
        and n_judges == n
        and np.array_equal(c_cand, c_judg)
    )
    s_hom_peer_nonzero = int(np.sum(s_hom[peer_mask] != 0.0))

    reasons: list[str] = []
    if n_comp_all > 1:
        reasons.append(f"Comparison graph is disconnected ({n_comp_all} components).")
    elif n_comp_peer > 1:
        reasons.append(f"Peer-only comparison graph (excluding self-judging) is disconnected ({n_comp_peer} components).")
    if singleton_blocks:
        reasons.append("Singleton blocks (K = n): s_hom === s_self identically, placing beta in the design nullspace.")
    elif s_hom_peer_nonzero == 0:
        reasons.append("Zero non-self block-homophily support (s_hom == 0 on all peer triples).")
    elif not beta_id:
        reasons.append("Homophily vector s_hom is collinear with a block coboundary psi_{c_j} - psi_{c_i} on observed triples.")
    if not peer_only and not active_alpha_only and len(judges_with_self) < n_judges:
        missing_j = n_judges - len(judges_with_self)
        reasons.append(f"{missing_j} judge(s) lack direct self-involved evaluations, leaving their alpha_k unidentifiable.")
    if full_with and not reasons:
        reasons.append("Full column rank achieved: (theta in 1^perp, alpha, beta) is uniquely identifiable by Theorem 1(b).")

    return {
        "n_candidates": n,
        "n_judges": n_judges,
        "n_candidate_blocks": n_unique_cand_blocks,
        "n_triples": m_rows,
        "is_connected": bool(n_comp_all == 1),
        "is_peer_graph_connected": bool(n_comp_peer == 1),
        "n_connected_components": int(n_comp_all),
        "singleton_blocks_K_equals_n": singleton_blocks,
        "s_hom_peer_nonzero_triples": s_hom_peer_nonzero,
        "judges_with_self_evaluations": len(judges_with_self),
        "all_alpha_supported": bool(len(judges_with_self) == n_judges),
        "design_cols_with_beta": cols_with_beta,
        "design_rank_with_beta": rk_with,
        "full_rank_with_beta": full_with,
        "nullity_with_beta": int(cols_with_beta - rk_with),
        "design_cols_without_beta": cols_without_beta,
        "design_rank_without_beta": rk_without,
        "full_rank_without_beta": full_without,
        "beta_identifiable": beta_id,
        "diagnosis": " ".join(reasons),
    }


# ==============================================================================
# STRUCTURED JSON AUDIT REPORT BUILDER
# ==============================================================================
def build_audit_report(
    payload_or_dataset: Any,
    family_map: dict[str, str] | None = None,
    delta_ref: float = 0.25,
    l2_reg: float = 1e-2,
    include_matrix_bd: bool = True,
) -> dict[str, Any]:
    """Run all estimators and Theorems 1-4 structural diagnostics on a peer-evaluation dataset
    and return a complete JSON-serializable audit report."""
    t0 = time.perf_counter()
    ds = (
        payload_or_dataset
        if isinstance(payload_or_dataset, HypergraphVoteDataset)
        else parse_vote_records(payload_or_dataset, family_map=family_map)
    )

    fits = fit_all_estimators(ds, l2_reg=l2_reg, include_matrix_bd=include_matrix_bd)
    c_mask = fits["pairwise_matrices"]["counts_mask"]
    c_raw = fits["pairwise_matrices"]["counts_raw"]
    W_graph = c_mask if float(np.sum(c_mask)) > 0 else c_raw

    graph_diag = compute_graph_conductance(W_graph, ds.candidate_blocks)
    id_check = check_identifiability_theorem1b(
        ds.tr_i,
        ds.tr_j,
        ds.tr_k,
        c_candidates=ds.candidate_blocks,
        c_judges=ds.judge_blocks,
        judge_self_candidate=ds.judge_self_candidate,
        s_pos=ds.s_pos,
        include_pos=ds.has_position_info,
        active_alpha_only=not (len(ds.judges) == len(ds.candidates) and np.all(ds.judge_self_candidate >= 0)),
        nonself_homophily=False,
    )

    # Block distribution & Theorem 1(a) phase boundary audit between smallest and largest candidate blocks
    fam_counts: dict[str, int] = {}
    for b_id in ds.candidate_blocks:
        fname = ds.families[int(b_id)]
        fam_counts[fname] = fam_counts.get(fname, 0) + 1
    sizes_sorted = sorted(fam_counts.values())
    n_min = sizes_sorted[0]
    n_max = sizes_sorted[-1]
    n_tot = len(ds.candidates)

    bd_primary = fits["bd_mle_pos_result"] if ds.has_position_info else fits["bd_mle_result"]
    beta_eff = float(bd_primary.beta) if bd_primary.beta is not None else 0.0
    tau_emp = graph_diag["empirical_tau_ratio"]
    tau_for_phase = float(tau_emp) if (tau_emp is not None and tau_emp > 0) else 1.0

    if n_max > n_min and beta_eff > 0 and delta_ref > 0:
        r_bias_val = compute_r_bias_mask(n_min, n_max, n_tot, max(0.0, beta_eff), delta_ref, tau_for_phase)
        tau_c_val = compute_tau_c(n_min, n_max, n_tot, max(0.0, beta_eff), delta_ref)
        beta_crit_val = compute_beta_crit(n_min, n_max, n_tot, delta_ref, tau_for_phase)
    else:
        r_bias_val = 0.0
        tau_c_val = 0.0
        beta_crit_val = compute_beta_crit(n_min, max(n_max, n_min + 1), max(n_tot, n_min + n_max + 1), delta_ref, tau_for_phase)

    # Theorem 4 conformity threshold proxy
    K_cand = len(sizes_sorted)
    m_avg = max(2, int(round(n_tot / float(max(2, K_cand)))))
    conf_diag = compute_conformity_thresholds(
        K=max(2, K_cand),
        m_b=m_avg,
        p_in=0.75,
        tau=max(0.01, tau_for_phase),
        beta=abs(beta_eff),
    )

    warnings: list[str] = []
    if ds.total_decisive_votes <= 1200:
        warnings.append(
            f"Low sample size (M={ds.total_decisive_votes} <= 1,200): finite-sample parameter variance can cause "
            "BD-MLE to trail simpler RC-Mask until M >= 3,600."
        )
    if graph_diag["phi_block"] < 0.05 and K_cand >= 2:
        warnings.append(
            f"Ultra-sparse cross-block conductance (phi_block={graph_diag['phi_block']:.4f} < 0.05): "
            "approaches Theorem 3 information-theoretic minimax failure boundary."
        )
    if math.isinf(r_bias_val) and r_bias_val > 0:
        warnings.append(
            "Two-bloc impossibility regime (K=2, R_bias^mask=+inf): self-masked baselines cannot eliminate "
            "inter-block inversion at any sampling budget."
        )
    elif r_bias_val > 1.0:
        warnings.append(
            f"Inversion regime detected (R_bias^mask={r_bias_val:.4f} > 1, tau_c={tau_c_val:.4f}): "
            "standard self-masked aggregators (RC-Mask, MLE-Mask, HodgeRank) invert close minority-vs-majority pairs."
        )
    if not id_check["beta_identifiable"]:
        warnings.append(f"Non-self block homophily beta is non-identifiable: {id_check['diagnosis']}")

    # Format rankings and pairwise Kendall correlations against primary debiased ranking
    ref_scores = bd_primary.theta
    estimator_summaries: dict[str, Any] = {}
    for est_name, s_vec in fits["scores"].items():
        order = np.argsort(-s_vec)
        estimator_summaries[est_name] = {
            "kendall_tau_vs_primary_bd_mle": round(kendall_tau_score(ref_scores, s_vec), 4),
            "ranking": [ds.candidates[int(idx)] for idx in order],
            "scores": {ds.candidates[idx]: round(float(s_vec[idx]), 5) for idx in range(n_tot)},
        }

    alpha_dict: dict[str, float] = {}
    for k_idx, j_name in enumerate(ds.judges):
        if k_idx < len(bd_primary.alpha):
            alpha_dict[j_name] = round(float(bd_primary.alpha[k_idx]), 5)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "schema_version": "1.0.0",
        "zenodo_doi": "10.5281/zenodo.25691791",
        "elapsed_ms": round(elapsed_ms, 2),
        "dataset_summary": {
            "n_candidates": n_tot,
            "n_judges": len(ds.judges),
            "n_blocks": K_cand,
            "block_counts": dict(sorted(fam_counts.items())),
            "min_block_size": n_min,
            "max_block_size": n_max,
            "block_imbalance_ratio": round(n_max / float(max(1, n_min)), 3),
            "total_raw_rows": ds.total_raw_rows,
            "total_decisive_votes": ds.total_decisive_votes,
            "unique_aggregated_cells": len(ds.tr_n),
            "has_position_info": ds.has_position_info,
        },
        "spectral_and_conductance_diagnostics": graph_diag,
        "phase_boundary_diagnostics": {
            "reference_quality_gap_delta": delta_ref,
            "effective_beta_used": round(beta_eff, 5),
            "effective_tau_used": round(tau_for_phase, 5),
            "R_bias_mask": "infinity" if math.isinf(r_bias_val) else round(float(r_bias_val), 4),
            "tau_c": "infinity" if math.isinf(tau_c_val) else round(float(tau_c_val), 4),
            "beta_crit": "infinity" if math.isinf(beta_crit_val) else round(float(beta_crit_val), 4),
            "gamma_c0_conformity_threshold": conf_diag["gamma_c0"],
            "gamma_c_block_threshold": conf_diag["gamma_c_block"],
        },
        "theorem1b_identifiability": id_check,
        "bias_parameter_estimates": {
            "primary_estimator": bd_primary.estimator,
            "beta_homophily_nats": round(float(bd_primary.beta), 5) if bd_primary.beta is not None else None,
            "delta_pos_first_slot_nats": round(float(bd_primary.delta_pos), 5) if bd_primary.delta_pos is not None else None,
            "alpha_self_preference_nats": alpha_dict,
            "converged": bd_primary.converged,
            "max_abs_gradient": float(f"{bd_primary.grad_norm:.2e}"),
        },
        "governance_warnings": warnings,
        "estimators": estimator_summaries,
    }
