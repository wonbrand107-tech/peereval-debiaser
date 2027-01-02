"""Comprehensive test suite for `peereval_debiaser`, CLI, proof JSON, and browser demo safety."""
from __future__ import annotations

import csv
import json
import math
import os
import re

import numpy as np
import pytest

from peereval_debiaser import (
    ESTIMATOR_NAMES,
    aggregate_pairwise_matrices,
    bd_mle_pos_scores,
    bd_mle_scores,
    build_audit_report,
    build_sbm_peer_environment,
    check_identifiability_theorem1b,
    compute_beta_crit,
    compute_conformity_thresholds,
    compute_empirical_gamma_c,
    compute_graph_conductance,
    compute_r_bias_mask,
    compute_tau_c,
    draw_hypergraph_outcomes,
    fit_all_estimators,
    fit_bd_mle,
    fit_bd_mle_pos,
    fit_matrix_bd_mle,
    hodgerank_scores,
    inter_block_inversion_rate,
    kendall_tau_score,
    matrix_bd_mle_scores,
    mle_mask_scores,
    parse_vote_records,
    peereval_prd_scores,
    rc_mask_scores,
    rc_raw_scores,
    sigmoid,
)
from peereval_debiaser.cli import main as cli_main

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OPEN_DATA_DIR = os.path.join(ROOT_DIR, "benchmarks", "open_data")
PROOF_JSON_PATH = os.path.join(ROOT_DIR, "benchmarks", "peereval_proof.json")
DEMO_HTML_PATH = os.path.join(ROOT_DIR, "demo", "index.html")


def test_all_8_estimators_centering_and_shapes() -> None:
    n, c, theta, alpha = build_sbm_peer_environment([3, 11, 5, 5], [0.50, 0.14, -0.18, -0.26])
    rng = np.random.default_rng(202601)
    obs = draw_hypergraph_outcomes(rng, c, theta, alpha, beta=0.90, p_in=0.75, tau_ratio=0.30, total_comparisons=3600)
    s_pos = rng.choice([-1.0, 1.0], size=len(obs["tr_n"]))

    w_raw, c_raw, w_mask, c_mask = aggregate_pairwise_matrices(
        obs["tr_i"], obs["tr_j"], obs["tr_k"], obs["tr_w"], obs["tr_n"], n_models=n
    )
    assert np.allclose(w_raw, obs["wins_raw"])
    assert np.allclose(w_mask, obs["wins_mask"])

    outputs = {
        "RC-Raw": rc_raw_scores(w_raw, c_raw),
        "RC-Mask": rc_mask_scores(w_mask, c_mask),
        "MLE-Mask": mle_mask_scores(w_mask, c_mask),
        "HodgeRank": hodgerank_scores(w_mask, c_mask),
        "PeerEval-PRD": peereval_prd_scores(obs["tr_i"], obs["tr_j"], obs["tr_k"], obs["tr_w"], obs["tr_n"], n),
        "BD-MLE": bd_mle_scores(obs["tr_i"], obs["tr_j"], obs["tr_k"], obs["tr_w"], obs["tr_n"], c),
        "Matrix-BD-MLE": matrix_bd_mle_scores(obs["tr_i"], obs["tr_j"], obs["tr_k"], obs["tr_w"], obs["tr_n"], c, K=4),
        "BD-MLE+Pos": bd_mle_pos_scores(obs["tr_i"], obs["tr_j"], obs["tr_k"], obs["tr_w"], obs["tr_n"], s_pos, c),
    }

    assert set(outputs.keys()) == set(ESTIMATOR_NAMES)
    for name, vec in outputs.items():
        assert vec.shape == (n,), f"{name} wrong shape"
        assert np.all(np.isfinite(vec)), f"{name} produced non-finite scores"
        assert abs(float(np.mean(vec))) < 1e-10, f"{name} is not centered on 1^perp"


def test_bd_mle_recovers_rank_above_masking_bias_threshold() -> None:
    sizes = [6, 22, 10, 10]
    n, c, theta, alpha = build_sbm_peer_environment(sizes, [0.50, 0.14, -0.18, -0.26])
    m1, m2 = (c == 0), (c == 1)
    rng = np.random.default_rng(10004)
    obs = draw_hypergraph_outcomes(rng, c, theta, alpha, beta=1.05, p_in=0.75, tau_ratio=0.15, total_comparisons=24000)

    s_rc_m = rc_mask_scores(obs["wins_mask"], obs["counts_mask"])
    s_mle_m = mle_mask_scores(obs["wins_mask"], obs["counts_mask"])
    s_hodge = hodgerank_scores(obs["wins_mask"], obs["counts_mask"])
    s_prd = peereval_prd_scores(obs["tr_i"], obs["tr_j"], obs["tr_k"], obs["tr_w"], obs["tr_n"], n)
    res_bd = fit_bd_mle(obs["tr_i"], obs["tr_j"], obs["tr_k"], obs["tr_w"], obs["tr_n"], c)

    for base_vec in (s_rc_m, s_mle_m, s_hodge, s_prd):
        assert inter_block_inversion_rate(theta, base_vec, m1, m2) > 0.55

    assert inter_block_inversion_rate(theta, res_bd.theta, m1, m2) < 0.05
    assert res_bd.beta is not None and abs(res_bd.beta - 1.05) < 0.12
    assert kendall_tau_score(theta, res_bd.theta) > kendall_tau_score(theta, s_rc_m) + 0.12


def test_k2_impossibility_theorem_and_bd_mle_recovery() -> None:
    sizes = [12, 36]
    n, c, theta, alpha = build_sbm_peer_environment(sizes, [0.50, 0.14])
    m1, m2 = (c == 0), (c == 1)
    assert math.isinf(compute_r_bias_mask(12, 36, 48, beta=0.90, delta=0.36, tau=3.0))
    assert math.isinf(compute_tau_c(12, 36, 48, beta=0.90, delta=0.36))

    rng = np.random.default_rng(113001)
    obs = draw_hypergraph_outcomes(rng, c, theta, alpha, beta=0.90, p_in=0.75, tau_ratio=3.0, total_comparisons=9600)
    s_rc_m = rc_mask_scores(obs["wins_mask"], obs["counts_mask"])
    s_prd = peereval_prd_scores(obs["tr_i"], obs["tr_j"], obs["tr_k"], obs["tr_w"], obs["tr_n"], n)
    res_bd = fit_bd_mle(obs["tr_i"], obs["tr_j"], obs["tr_k"], obs["tr_w"], obs["tr_n"], c)

    assert inter_block_inversion_rate(theta, s_rc_m, m1, m2) > 0.65
    assert inter_block_inversion_rate(theta, s_prd, m1, m2) > 0.65
    assert inter_block_inversion_rate(theta, res_bd.theta, m1, m2) < 0.05


def test_matrix_bd_mle_under_adversarial_coalition() -> None:
    sizes = [6, 22, 10, 10]
    n, c, theta, alpha = build_sbm_peer_environment(sizes, [0.50, 0.14, -0.18, -0.26])
    m1, m2 = (c == 0), (c == 1)
    B_mat = np.array(
        [
            [0.60, -0.45, 0.0, 0.0],
            [0.0, 1.35, 0.0, 0.0],
            [0.0, 0.0, 0.85, 0.0],
            [0.0, 0.0, 0.0, 1.05],
        ]
    )
    A = np.where(c[:, None] == c[None, :], 0.75, 0.75 * 0.30)
    np.fill_diagonal(A, 0.75)
    iu, ju = np.triu_indices(n, 1)
    n_pairs = len(iu)
    probs_flat = (A[:, iu] * A[:, ju]).ravel()
    probs_flat /= np.sum(probs_flat)

    rng = np.random.default_rng(150007)
    cnt = rng.multinomial(14400, probs_flat)
    nz = np.nonzero(cnt)[0]
    tk = (nz // n_pairs).astype(np.int32)
    pidx = nz % n_pairs
    ti, tj = iu[pidx].astype(np.int32), ju[pidx].astype(np.int32)
    tn = cnt[nz].astype(np.float64)
    s_self = (ti == tk).astype(float) - (tj == tk).astype(float)
    tw = rng.binomial(cnt[nz], sigmoid((theta[ti] - theta[tj]) + alpha[tk] * s_self + B_mat[c[tk], c[ti]] - B_mat[c[tk], c[tj]])).astype(np.float64)

    pm = (tk != ti) & (tk != tj)
    wm = np.zeros((n, n), dtype=float)
    np.add.at(wm, (ti[pm], tj[pm]), tw[pm])
    np.add.at(wm, (tj[pm], ti[pm]), tn[pm] - tw[pm])
    s_rc_m = rc_mask_scores(wm, wm + wm.T)
    res_sbd = fit_bd_mle(ti, tj, tk, tw, tn, c)
    res_mbd = fit_matrix_bd_mle(ti, tj, tk, tw, tn, c, K=4)

    inv_rc = inter_block_inversion_rate(theta, s_rc_m, m1, m2)
    inv_sbd = inter_block_inversion_rate(theta, res_sbd.theta, m1, m2)
    inv_mbd = inter_block_inversion_rate(theta, res_mbd.theta, m1, m2)
    assert inv_rc > 0.85
    assert inv_mbd <= inv_sbd
    assert inv_mbd < 0.06


def test_bd_mle_pos_recovers_display_order_bias() -> None:
    sizes = [6, 22, 10, 10]
    n, c, theta, alpha = build_sbm_peer_environment(sizes, [0.50, 0.14, -0.18, -0.26])
    A = np.where(c[:, None] == c[None, :], 0.75, 0.75 * 0.30)
    np.fill_diagonal(A, 0.75)
    iu, ju = np.triu_indices(n, 1)
    n_pairs = len(iu)
    probs_flat = (A[:, iu] * A[:, ju]).ravel()
    probs_flat /= np.sum(probs_flat)

    rng = np.random.default_rng(172005)
    cnt = rng.multinomial(12000, probs_flat)
    nz = np.nonzero(cnt)[0]
    tk = (nz // n_pairs).astype(np.int32)
    pidx = nz % n_pairs
    ti, tj = iu[pidx].astype(np.int32), ju[pidx].astype(np.int32)
    tn_tot = cnt[nz]
    n_ab = rng.binomial(tn_tot, 0.68)
    n_ba = tn_tot - n_ab
    s_self = (ti == tk).astype(float) - (tj == tk).astype(float)
    s_hom = (c[ti] == c[tk]).astype(float) - (c[tj] == c[tk]).astype(float)
    eta = (theta[ti] - theta[tj]) + alpha[tk] * s_self + 0.90 * s_hom
    dpos_true = 0.80
    w_ab = rng.binomial(n_ab, sigmoid(eta + dpos_true))
    w_ba = rng.binomial(n_ba, sigmoid(eta - dpos_true))

    res_unadj = fit_bd_mle(ti, tj, tk, (w_ab + w_ba).astype(float), tn_tot.astype(float), c)

    ab_nz, ba_nz = n_ab > 0, n_ba > 0
    oi = np.concatenate([ti[ab_nz], ti[ba_nz]])
    oj = np.concatenate([tj[ab_nz], tj[ba_nz]])
    ok = np.concatenate([tk[ab_nz], tk[ba_nz]])
    ow = np.concatenate([w_ab[ab_nz], w_ba[ba_nz]]).astype(float)
    on = np.concatenate([n_ab[ab_nz], n_ba[ba_nz]]).astype(float)
    opos = np.concatenate([np.ones(int(np.sum(ab_nz))), -np.ones(int(np.sum(ba_nz)))])
    res_pos = fit_bd_mle_pos(oi, oj, ok, ow, on, opos, c)

    assert res_pos.delta_pos is not None
    assert abs(res_pos.delta_pos - dpos_true) < 0.08
    rmse_unadj = float(np.sqrt(np.mean((res_unadj.theta - theta) ** 2)))
    rmse_pos = float(np.sqrt(np.mean((res_pos.theta - theta) ** 2)))
    assert rmse_pos < rmse_unadj


def test_closed_form_diagnostics_and_conformity_monotonicity() -> None:
    tau_c = compute_tau_c(6, 22, 48, beta=0.90, delta=0.36)
    assert tau_c == pytest.approx(0.7710, abs=5e-4)
    assert compute_r_bias_mask(6, 22, 48, beta=0.90, delta=0.36, tau=tau_c) == pytest.approx(1.0, abs=1e-6)
    assert compute_beta_crit(1, 4, 15, delta=0.0888, tau=0.9653) == pytest.approx(0.3762, abs=5e-4)

    # Conductance at tau_c and disconnected check
    c = np.concatenate([np.full(s, idx, dtype=np.int32) for idx, s in enumerate([6, 22, 10, 10])])
    A_c = np.where(c[:, None] == c[None, :], 0.75, 0.75 * tau_c)
    np.fill_diagonal(A_c, 0.0)
    W_c = A_c.T @ A_c
    np.fill_diagonal(W_c, 0.0)
    gm = compute_graph_conductance(W_c, c)
    assert gm["phi_block"] == pytest.approx(0.5314, abs=5e-4)
    assert gm["is_connected"] is True

    W_disc = np.zeros((6, 6))
    W_disc[0, 1] = W_disc[1, 0] = W_disc[1, 2] = W_disc[2, 1] = 1.0
    W_disc[3, 4] = W_disc[4, 3] = W_disc[4, 5] = W_disc[5, 4] = 1.0
    gm_disc = compute_graph_conductance(W_disc, np.array([0, 0, 0, 1, 1, 1]))
    assert gm_disc["is_connected"] is False
    assert gm_disc["phi_block"] == 0.0

    # Theorem 4 fragmentation monotonicity & numerical Jacobian agreement
    c0_low = compute_conformity_thresholds(2, 24, 0.75, 0.15, 1.20)["gamma_c0"]
    c0_mid = compute_conformity_thresholds(2, 24, 0.75, 0.40, 1.20)["gamma_c0"]
    c0_hi = compute_conformity_thresholds(2, 24, 0.75, 1.05, 1.20)["gamma_c0"]
    assert c0_low == pytest.approx(1.0725, abs=5e-4)
    assert c0_mid == pytest.approx(1.1363, abs=5e-4)
    assert c0_hi == pytest.approx(1.1682, abs=5e-4)
    assert c0_low < c0_mid < c0_hi

    # Exact Jacobian check on K=3, m_b=5
    K, m_b = 3, 5
    c3 = np.repeat(np.arange(K, dtype=np.int32), m_b)
    A3 = np.where(c3[:, None] == c3[None, :], 0.75, 0.75 * 0.45)
    np.fill_diagonal(A3, 0.0)
    W3 = A3.T @ A3
    np.fill_diagonal(W3, 0.0)
    Wb3 = [A3[c3 == b, :].T @ A3[c3 == b, :] for b in range(K)]
    for Wb_e in Wb3:
        np.fill_diagonal(Wb_e, 0.0)
    gc_num = compute_empirical_gamma_c(W3, c3, Wb3, beta=0.80)
    gc_th = compute_conformity_thresholds(K, m_b, 0.75, 0.45, 0.80)["gamma_c0"]
    # Note tanh(log pi) vs n*pi scaling agrees at 0 up to constant factor 1, so gamma_c0 matches closely!
    assert abs(gc_num - gc_th) < 1e-3


def test_theorem1b_identifiability_four_regimes_and_real_holdout() -> None:
    # 1) Identifiable general K=3
    c_gen = np.array([0, 0, 0, 1, 1, 1, 2, 2, 2], dtype=np.int32)
    rows_gen = []
    for i in range(9):
        for j in range(i + 1, 9):
            for k in range(9):
                rows_gen.append((k, i, j))
    chk_gen = check_identifiability_theorem1b(
        np.array([r[1] for r in rows_gen]),
        np.array([r[2] for r in rows_gen]),
        np.array([r[0] for r in rows_gen]),
        c_candidates=c_gen,
    )
    assert chk_gen["full_rank_with_beta"] is True
    assert chk_gen["beta_identifiable"] is True

    # 2) Disconnected 2-component graph
    c_disc = np.array([0, 0, 1, 1, 2, 2, 3, 3], dtype=np.int32)
    rows_disc = []
    for comp in ([0, 1, 2, 3], [4, 5, 6, 7]):
        for i in comp:
            for j in comp:
                if i < j:
                    for k in comp:
                        rows_disc.append((k, i, j))
    chk_disc = check_identifiability_theorem1b(
        np.array([r[1] for r in rows_disc]),
        np.array([r[2] for r in rows_disc]),
        np.array([r[0] for r in rows_disc]),
        c_candidates=c_disc,
    )
    assert chk_disc["is_connected"] is False
    assert chk_disc["full_rank_with_beta"] is False

    # 3) Real holdout_votes.json K = n = 7 singleton blocks
    hv_path = os.path.join(OPEN_DATA_DIR, "holdout_votes.json")
    with open(hv_path, encoding="utf-8") as f:
        ds_hold = parse_vote_records(json.load(f))
    chk_hold = check_identifiability_theorem1b(
        ds_hold.tr_i,
        ds_hold.tr_j,
        ds_hold.tr_k,
        c_candidates=ds_hold.candidate_blocks,
        s_pos=ds_hold.s_pos,
        include_pos=True,
    )
    assert chk_hold["singleton_blocks_K_equals_n"] is True
    assert chk_hold["design_cols_with_beta"] == 15
    assert chk_hold["design_rank_with_beta"] == 14
    assert chk_hold["design_cols_without_beta"] == 14
    assert chk_hold["design_rank_without_beta"] == 14
    assert chk_hold["beta_identifiable"] is False
    assert chk_hold["full_rank_without_beta"] is True

    # 4) One-sided K=2 peer-only coboundary degeneracy
    c_k2 = np.array([0, 0, 0, 1, 1, 1], dtype=np.int32)
    rows_k2 = []
    for grp in ([0, 1, 2], [3, 4, 5]):
        for i in grp:
            for j in grp:
                if i < j:
                    for k in range(6):
                        if k != i and k != j:
                            rows_k2.append((k, i, j))
    for i in [0, 1, 2]:
        for j in [3, 4, 5]:
            for k in [0, 1, 2]:
                if k != i:
                    rows_k2.append((k, i, j))
    chk_k2 = check_identifiability_theorem1b(
        np.array([r[1] for r in rows_k2]),
        np.array([r[2] for r in rows_k2]),
        np.array([r[0] for r in rows_k2]),
        c_candidates=c_k2,
        peer_only=True,
    )
    assert chk_k2["beta_identifiable"] is False
    assert chk_k2["full_rank_with_beta"] is False


def test_cli_subcommands_emit_valid_json(tmp_path) -> None:
    csv_path = tmp_path / "votes.csv"
    out_audit = tmp_path / "audit.json"
    out_phase = tmp_path / "phase.json"
    out_id = tmp_path / "ident.json"

    cands = [("m1", "FamA"), ("m2", "FamA"), ("m3", "FamB"), ("m4", "FamB"), ("m5", "FamC"), ("m6", "FamC")]
    rng = np.random.default_rng(42)
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["judge", "model_a", "model_b", "winner", "family_a", "family_b", "judge_family", "s_pos"])
        for _ in range(240):
            ia, ib = rng.choice(6, size=2, replace=False)
            ik = int(rng.integers(0, 6))
            win = "A" if rng.random() < sigmoid((ib - ia) * 0.3 + (0.8 if cands[ik][1] == cands[ia][1] else 0.0)) else "B"
            w.writerow([cands[ik][0], cands[ia][0], cands[ib][0], win, cands[ia][1], cands[ib][1], cands[ik][1], "1"])

    assert cli_main(["audit", str(csv_path), "-o", str(out_audit)]) == 0
    rep = json.loads(out_audit.read_text(encoding="utf-8"))
    assert set(rep["estimators"].keys()) == set(ESTIMATOR_NAMES)
    assert rep["theorem1b_identifiability"]["full_rank_with_beta"] is True

    assert (
        cli_main(
            [
                "phase-boundary",
                "--n-a",
                "6",
                "--n-b",
                "22",
                "--n-neutral",
                "20",
                "--beta",
                "0.90",
                "--delta",
                "0.36",
                "--tau",
                "0.30",
                "-o",
                str(out_phase),
            ]
        )
        == 0
    )
    ph = json.loads(out_phase.read_text(encoding="utf-8"))
    assert ph["regime"] == "ASYMPTOTIC_INVERSION"
    assert ph["tau_c"] == pytest.approx(0.770959, abs=1e-4)

    hv_path = os.path.join(OPEN_DATA_DIR, "holdout_votes.json")
    assert cli_main(["verify-identifiability", hv_path, "-o", str(out_id)]) == 0
    id_rep = json.loads(out_id.read_text(encoding="utf-8"))
    assert id_rep["design_rank_with_beta"] == 14
    assert id_rep["design_rank_without_beta"] == 14


def test_demo_html_standalone_and_no_unsafe_dom_sinks() -> None:
    assert os.path.exists(DEMO_HTML_PATH), "demo/index.html is missing"
    html = open(DEMO_HTML_PATH, encoding="utf-8").read()

    # Zero unsafe DOM HTML injection or dynamic eval sinks anywhere
    forbidden_patterns = [
        r"\.innerHTML\b",
        r"\.outerHTML\b",
        r"insertAdjacentHTML\s*\(",
        r"document\.write\s*\(",
        r"document\.writeln\s*\(",
        r"\beval\s*\(",
        r"new\s+Function\s*\(",
    ]
    for pat in forbidden_patterns:
        assert re.search(pat, html) is None, f"Forbidden unsafe DOM/JS sink matched: {pat}"

    # Zero external script/stylesheet/font network dependencies (works 100% offline over file://)
    assert re.search(r"<script[^>]+src\s*=\s*['\"]https?://", html, re.IGNORECASE) is None
    assert re.search(r"<link[^>]+href\s*=\s*['\"]https?://", html, re.IGNORECASE) is None

    # Required interactive features & real-data figures embedded
    for token in ("RC-Raw", "RC-Mask", "BD-MLE", "939,499", "4,196", "0.2440", "0.5673", "10.5281/zenodo.25691791"):
        assert token in html, f"Expected token {token!r} missing from demo/index.html"


def test_fast_kendall_tau_matches_scipy_including_ties() -> None:
    from scipy.stats import kendalltau

    rng = np.random.default_rng(991)
    for _ in range(10):
        x = rng.normal(size=48)
        y = rng.normal(size=48)
        assert kendall_tau_score(x, y) == pytest.approx(float(kendalltau(x, y).statistic), abs=1e-14)
        xt = rng.integers(0, 6, size=30).astype(float)
        yt = rng.integers(0, 6, size=30).astype(float)
        assert kendall_tau_score(xt, yt) == pytest.approx(float(kendalltau(xt, yt).statistic), abs=1e-14)


def test_benchmark_proof_json_integrity() -> None:
    assert os.path.exists(PROOF_JSON_PATH), "benchmarks/peereval_proof.json is missing"
    proof = json.loads(open(PROOF_JSON_PATH, encoding="utf-8").read())

    r1 = proof["real_dataset1_ibm900k"]
    assert proof["meta"]["monte_carlo_seeds"] == 100
    assert r1["used_exact_parquet_prompt_clusters"] is True
    assert r1["row_accounting"]["total_rows"] == 939499
    assert r1["row_accounting"]["pooled_decisive_rows"] == 858099
    assert r1["pooled_939k"]["common_bd_mle"]["beta_nonself"]["est"] == pytest.approx(0.2440, abs=5e-4)

    r2 = proof["real_dataset2_holdout"]
    assert r2["total_votes"] == 4196
    assert r2["theorem1b_singleton_identifiability"]["design_rank_with_beta"] == 14
    assert r2["theorem1b_singleton_identifiability"]["design_rank_without_beta"] == 14
    assert r2["estimator_comparison"]["bd_mle_pos"]["cv5_vote_logloss"] == pytest.approx(0.5673, abs=5e-4)

    r3 = proof["real_dataset3_arena_peereval"]
    assert r3["empirical_tau_ratio"] == pytest.approx(0.9653, abs=5e-4)
    assert r3["critical_homophily_beta_singleton_inversion"] == pytest.approx(0.3762, abs=5e-4)

    assert proof["theorem_stress_tests"]["thm1_match_rate_pct"] == 100.0
    assert set(proof["cpu_latency_and_memory"]["scales"].keys()) == {"n_24", "n_48", "n_96", "n_192"}


def test_license_and_no_hardcoded_local_paths() -> None:
    lic_path = os.path.join(ROOT_DIR, "LICENSE")
    assert os.path.exists(lic_path), "LICENSE file is missing"
    lic_text = open(lic_path, encoding="utf-8").read()
    assert "MIT License" in lic_text

    suite_path = os.path.join(ROOT_DIR, "benchmarks", "run_comprehensive_suite.py")
    readme_path = os.path.join(ROOT_DIR, "README.md")
    win_local = "C:" + "\\Users\\" + "A"
    posix_local = "C:/" + "Users/" + "A"
    for path in (suite_path, readme_path, DEMO_HTML_PATH):
        content = open(path, encoding="utf-8").read()
        assert win_local not in content and posix_local not in content, f"Hardcoded local path in {path}"


def test_docs_and_demo_verbatim_sync_with_proof_json() -> None:
    proof = json.loads(open(PROOF_JSON_PATH, encoding="utf-8").read())
    readme = open(os.path.join(ROOT_DIR, "README.md"), encoding="utf-8").read()
    demo = open(DEMO_HTML_PATH, encoding="utf-8").read()

    # Verify RFC-4180 CSV quoted-field parser and backtracking line search exist in demo/index.html
    assert "function parseCSVLine(" in demo
    assert "while (alphaLS >= 1e-4)" in demo

    # Exact formatted values computed directly from benchmarks/peereval_proof.json
    rt_str = f"{proof['meta']['total_runtime_seconds']:.2f}s"
    r1 = proof["real_dataset1_ibm900k"]
    r2 = proof["real_dataset2_holdout"]
    r3 = proof["real_dataset3_arena_peereval"]
    mc = proof["monte_carlo_stress_suite"]

    gpt120_prm_ci_hi = f"{r1['arena_hard_v2']['judge_specific_bd_mle']['per_judge']['openai/gpt-oss-120b']['beta_k']['prompt_ci_high']:.4f}"
    gpt120_uid_ci_hi = f"{r1['arena_hard_v2']['judge_specific_bd_mle']['per_judge']['openai/gpt-oss-120b']['beta_k']['uid_ci_high']:.4f}"
    pooled_prm_ci_lo = f"{r1['pooled_939k']['common_bd_mle']['beta_nonself']['prompt_ci_low']:.4f}"
    pooled_prm_ci_hi = f"{r1['pooled_939k']['common_bd_mle']['beta_nonself']['prompt_ci_high']:.4f}"
    pooled_uid_ci_lo = f"{r1['pooled_939k']['common_bd_mle']['beta_nonself']['uid_ci_low']:.4f}"
    pooled_uid_ci_hi = f"{r1['pooled_939k']['common_bd_mle']['beta_nonself']['uid_ci_high']:.4f}"
    qwen_prd_inv = f"{100.0 * r1['controlled_asymmetric_panels']['qwen_majority_80_20']['peereval_prd']['inter_family_inversion']['mean']:.2f}%"
    qwen_bd_inv = f"{100.0 * r1['controlled_asymmetric_panels']['qwen_majority_80_20']['bd_mle']['inter_family_inversion']['mean']:.2f}%"
    oai_bd_inv = f"{100.0 * r1['controlled_asymmetric_panels']['openai_majority_80_20']['bd_mle']['inter_family_inversion']['mean']:.2f}%"
    full_bd_inv = f"{100.0 * r1['controlled_asymmetric_panels']['full_shipped_panel']['bd_mle']['inter_family_inversion']['mean']:.2f}%"

    gem_alpha = f"+{r2['bd_mle_parameters']['per_model']['gemini-2.5-pro']['alpha_k']['est']:.4f}"
    claude_alpha = f"+{r2['bd_mle_parameters']['per_model']['claude-opus-4-20250514']['alpha_k']['est']:.4f}"

    tau_crit_pool = f"{r3['ibm900k_empirical_homophily_overlay']['critical_tau_at_pooled_beta']:.4f}"
    tau_crit_maxj = f"{r3['ibm900k_empirical_homophily_overlay']['critical_tau_at_max_judge_beta']:.4f}"

    minimax = mc["honest_failure_boundaries"]["minimax_failure_tau_0p005_beta_2p60"]
    mm_bd_inv = f"{100.0 * minimax['bd_mle_inversion']['mean']:.2f}%"
    mm_rc_inv = f"{100.0 * minimax['rc_masked_inversion']['mean']:.2f}%"
    mm_bd_kt = f"{minimax['bd_mle_kendall_tau']['mean']:.4f}"

    co = mc["honest_failure_boundaries"]["small_sample_variance_crossover"]
    m240_rc = f"{co['M_240']['biased_rc_masked_kendall_tau']['mean']:.4f}"
    m240_bd = f"{co['M_240']['biased_bd_mle_kendall_tau']['mean']:.4f}"
    m480_rc = f"{co['M_480']['biased_rc_masked_kendall_tau']['mean']:.4f}"
    m480_bd = f"{co['M_480']['biased_bd_mle_kendall_tau']['mean']:.4f}"
    m1200_rc = f"{co['M_1200']['biased_rc_masked_kendall_tau']['mean']:.4f}"
    m1200_bd = f"{co['M_1200']['biased_bd_mle_kendall_tau']['mean']:.4f}"
    m3600_bd = f"{co['M_3600']['biased_bd_mle_kendall_tau']['mean']:.4f}"
    m7200_bd = f"{co['M_7200']['biased_bd_mle_kendall_tau']['mean']:.4f}"

    fl30 = mc["misspecification_stress_suite"]["label_misclassification_sweep"]["flip_30pct"]
    fl30_beta = f"{fl30['bd_mle_noisy_beta_hat']['mean']:.4f}"
    fl30_bd_inv = f"{100.0 * fl30['bd_mle_noisy_labels_inversion']['mean']:.2f}%"
    fl30_rc_inv = f"{100.0 * fl30['rc_masked_inversion']['mean']:.2f}%"

    lat = proof["cpu_latency_and_memory"]["scales"]
    lat_bd_24 = f"{lat['n_24']['estimators']['BD-MLE']['median_ms']:.3f} ms"
    lat_bd_192 = f"{lat['n_192']['estimators']['BD-MLE']['median_ms']:.3f} ms"

    for required_readme_tok in (
        rt_str,
        gpt120_prm_ci_hi,
        gpt120_uid_ci_hi,
        pooled_prm_ci_lo,
        pooled_prm_ci_hi,
        pooled_uid_ci_lo,
        pooled_uid_ci_hi,
        qwen_prd_inv,
        qwen_bd_inv,
        oai_bd_inv,
        full_bd_inv,
        gem_alpha,
        claude_alpha,
        tau_crit_pool,
        tau_crit_maxj,
        mm_bd_inv,
        mm_rc_inv,
        mm_bd_kt,
        m240_rc,
        m240_bd,
        m480_rc,
        m480_bd,
        m1200_rc,
        m1200_bd,
        m3600_bd,
        m7200_bd,
        fl30_beta,
        fl30_bd_inv,
        fl30_rc_inv,
        lat_bd_24,
        lat_bd_192,
    ):
        assert required_readme_tok in readme, f"README.md missing verbatim proof value {required_readme_tok!r}"

    m72k_rc_inv = f"{100.0 * mc['sim1_static_phase_transition']['large_sample_10x_at_tau_0p15_M72000']['rc_masked_inversion']['mean']:.2f}%"
    coal_mbd_inv = f"{100.0 * mc['misspecification_stress_suite']['asymmetric_coalition_matrix']['matrix_bd_mle_inversion']['mean']:.2f}%"
    fb_rc_inv = f"{100.0 * mc['conformity_dynamics_and_stabilization']['dynamic_feedback_stabilization']['gamma_1p5']['rc_masked_feedback_inversion']['mean']:.2f}%"

    for required_demo_tok in (
        rt_str,
        gpt120_prm_ci_hi,
        gpt120_uid_ci_hi,
        pooled_prm_ci_lo,
        pooled_prm_ci_hi,
        pooled_uid_ci_lo,
        pooled_uid_ci_hi,
        qwen_prd_inv,
        qwen_bd_inv,
        oai_bd_inv,
        full_bd_inv,
        gem_alpha,
        claude_alpha,
        m72k_rc_inv,
        coal_mbd_inv,
        fb_rc_inv,
        mm_bd_inv,
        mm_rc_inv,
        mm_bd_kt,
        m1200_rc,
        m1200_bd,
        fl30_beta,
        fl30_bd_inv,
        fl30_rc_inv,
        "100 Fixed Seeds; n=192 & Feedback: 50 Seeds",
    ):
        assert required_demo_tok in demo, f"demo/index.html missing verbatim proof value {required_demo_tok!r}"

    # Ensure zero stale 25-seed / cell-bootstrap / unstored numbers remain in README.md or demo/index.html
    stale_tokens = (
        "81.26s",
        "77.48s",
        "0.3669",
        "0.2350",
        "0.2535",
        "58.87%",
        "17.12%",
        "97.58%",
        "40.33%",
        "0.5236",
        "0.8730",
        "45.23%",
        "96.40%",
        "1.4897",
        "0.9235",
        "25 Fixed Seeds",
    )
    for st in stale_tokens:
        assert st not in readme, f"Stale non-JSON number {st!r} found in README.md"
        assert st not in demo, f"Stale non-JSON number {st!r} found in demo/index.html"


def test_numeric_model_id_winner_parsing_and_matrix_beta_gauge_invariance() -> None:
    # 1. Numeric model IDs '0' and '1' must match exact candidate names BEFORE generic '1'/'0' aliases.
    records = [
        {"judge": "j1", "model_a": "0", "model_b": "1", "winner": "1"},
        {"judge": "j1", "model_a": "0", "model_b": "1", "winner": "1"},
        {"judge": "j2", "model_a": "0", "model_b": "1", "winner": "0"},
    ]
    ds = parse_vote_records(records)
    idx0 = ds.candidates.index("0")
    idx1 = ds.candidates.index("1")
    w_raw, c_raw, _, _ = aggregate_pairwise_matrices(ds.tr_i, ds.tr_j, ds.tr_k, ds.tr_w, ds.tr_n, len(ds.candidates))
    assert c_raw[idx0, idx1] == pytest.approx(3.0)
    assert w_raw[idx1, idx0] == pytest.approx(2.0), "winner='1' must credit model_b='1', not model_a='0'"
    assert w_raw[idx0, idx1] == pytest.approx(1.0), "winner='0' must credit model_a='0', not model_b='1'"

    # 2. Matrix-BD-MLE scalar beta must be gauge-invariant under the zero-anchored last column B[:, K-1] == 0.
    sizes = [6, 6, 6, 6]
    n, c, theta, alpha = build_sbm_peer_environment(sizes, [0.30, 0.10, -0.10, -0.30])
    rng = np.random.default_rng(20270102)
    obs = draw_hypergraph_outcomes(rng, c, theta, alpha, beta=1.00, p_in=0.75, tau_ratio=0.40, total_comparisons=18000)
    res_mbd = fit_matrix_bd_mle(obs["tr_i"], obs["tr_j"], obs["tr_k"], obs["tr_w"], obs["tr_n"], c, K=4)
    assert res_mbd.beta is not None
    assert abs(res_mbd.beta - 1.00) < 0.15, f"Expected gauge-invariant beta~1.00, got {res_mbd.beta:.4f}"
