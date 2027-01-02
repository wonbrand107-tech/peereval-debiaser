"""Peer-evaluation ranking estimators and endogenous hypergraph generative utilities.

Implements the 8 estimators evaluated in:
  'Spectral and Block-Homophily Thresholds for Latent Rank Recovery under
   Self-Preference and Second-Order Conformity' (Zenodo DOI: 10.5281/zenodo.25691791)

Estimators:
  1. RC-Raw        : Unmasked Rank Centrality (Negahban, Oh, & Shah, 2017)
  2. RC-Mask       : Diagonal self-masked Rank Centrality
  3. MLE-Mask      : Self-masked regularized BTL MLE (Chen et al., 2019)
  4. HodgeRank     : Weighted combinatorial Hodge projection (Jiang et al., 2011)
  5. PeerEval-PRD  : Iterative peer-reputation judge weighting (Jing & Du, 2026)
  6. BD-MLE        : Bias-Decomposed Hypergraph MLE (theta, alpha_k, beta)
  7. Matrix-BD-MLE : Directed coalition-matrix BD-MLE with outgroup-neutrality anchoring
  8. BD-MLE+Pos    : Display-order position-bias-coupled BD-MLE (theta, alpha_k, beta, delta_pos)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.optimize import minimize
from scipy.stats import kendalltau

ESTIMATOR_NAMES: tuple[str, ...] = (
    "RC-Raw",
    "RC-Mask",
    "MLE-Mask",
    "HodgeRank",
    "PeerEval-PRD",
    "BD-MLE",
    "Matrix-BD-MLE",
    "BD-MLE+Pos",
)


def sigmoid(x: np.ndarray | float) -> np.ndarray | float:
    """Numerically stable logistic link function sigma(u) = 1 / (1 + exp(-u))."""
    return 1.0 / (1.0 + np.exp(-np.clip(x, -36.0, 36.0)))


_TRIU_CACHE: dict[int, tuple[np.ndarray, np.ndarray]] = {}


def kendall_tau_score(x: np.ndarray, y: np.ndarray) -> float:
    """Exact Kendall's tau-b rank correlation between two score vectors."""
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    n = len(xa)
    if n <= 1:
        return 0.0
    if n <= 256:
        ij = _TRIU_CACHE.get(n)
        if ij is None:
            ij = np.triu_indices(n, 1)
            _TRIU_CACHE[n] = ij
        iu, ju = ij
        sx = np.sign(xa[iu] - xa[ju])
        sy = np.sign(ya[iu] - ya[ju])
        nx = int(np.count_nonzero(sx))
        ny = int(np.count_nonzero(sy))
        if nx == 0 or ny == 0:
            return 0.0
        return float(np.dot(sx, sy) / np.sqrt(float(nx) * float(ny)))
    res = kendalltau(xa, ya)
    return 0.0 if np.isnan(res.statistic) else float(res.statistic)


def top_k_recall(true_theta: np.ndarray, est_theta: np.ndarray, k: int) -> float:
    """Fraction of true top-k items recovered inside the estimated top-k set."""
    n = len(true_theta)
    k_eff = max(1, min(int(k), n))
    true_top = set(np.argsort(-np.asarray(true_theta))[:k_eff].tolist())
    est_top = set(np.argsort(-np.asarray(est_theta))[:k_eff].tolist())
    return len(true_top & est_top) / float(k_eff)


def inter_block_inversion_rate(
    true_theta: np.ndarray,
    est_theta: np.ndarray,
    mask_a: np.ndarray,
    mask_b: np.ndarray,
) -> float:
    """Fraction of pairs (i in C_a, j in C_b) with theta*_i > theta*_j where est_i < est_j."""
    ta, tb = np.asarray(true_theta)[mask_a], np.asarray(true_theta)[mask_b]
    ea, eb = np.asarray(est_theta)[mask_a], np.asarray(est_theta)[mask_b]
    valid = ta[:, None] > tb[None, :]
    n_valid = int(np.sum(valid))
    if n_valid == 0:
        return 0.0
    inv = (ea[:, None] < eb[None, :]) & valid
    return float(np.sum(inv)) / float(n_valid)


@dataclass
class BDMLEResult:
    """Structured output from BD-MLE, Matrix-BD-MLE, and BD-MLE+Pos fits."""

    theta: np.ndarray
    alpha: np.ndarray
    beta: float | None
    delta_pos: float | None = None
    B_matrix: np.ndarray | None = None
    nll: float = 0.0
    grad_norm: float = 0.0
    converged: bool = True
    estimator: str = "BD-MLE"


@dataclass
class HypergraphVoteDataset:
    """Canonical indexed representation of a 3-uniform peer-evaluation dataset."""

    candidates: list[str]
    judges: list[str]
    families: list[str]
    candidate_blocks: np.ndarray
    judge_blocks: np.ndarray
    judge_self_candidate: np.ndarray
    judge_targets: list[list[int]]
    tr_i: np.ndarray
    tr_j: np.ndarray
    tr_k: np.ndarray
    tr_w: np.ndarray
    tr_n: np.ndarray
    s_pos: np.ndarray
    has_position_info: bool
    total_decisive_votes: int
    total_raw_rows: int


def _infer_family_from_name(model_name: str) -> str:
    low = model_name.lower()
    if "claude" in low or "anthropic" in low:
        return "Anthropic"
    if low.startswith(("gpt", "chatgpt", "o1", "o3", "o4", "openai/")):
        return "OpenAI"
    if "gemini" in low or "gemma" in low:
        return "Google"
    if "qwen" in low or "qwq" in low or "alibaba" in low:
        return "Alibaba/Qwen"
    if "deepseek" in low:
        return "DeepSeek"
    if "mistral" in low or "mixtral" in low:
        return "Mistral"
    if "grok" in low or "xai" in low:
        return "xAI"
    if "nemotron" in low or low.startswith("nvidia/"):
        return "NVIDIA"
    if "llama" in low or "meta-" in low:
        return "Meta"
    if "command" in low or "cohere" in low:
        return "Cohere"
    if "glm" in low or "zhipu" in low:
        return "Zhipu"
    if "yi-" in low:
        return "01.AI"
    if "falcon" in low:
        return "TII"
    if "athene" in low or "nexusflow" in low:
        return "Nexusflow"
    if "guanaco" in low:
        return "UW/Dettmers"
    return f"Singleton:{model_name}"


def parse_vote_records(
    payload: Any,
    family_map: dict[str, str] | None = None,
    canonical_self_pairs: set[tuple[str, str]] | None = None,
) -> HypergraphVoteDataset:
    """Parse flexible JSON/CSV vote structures into a canonical `HypergraphVoteDataset`.

    Supported schemas:
      1. `ibm900k_aggregated_triples.json` dict (`arena_hard_v2_decisive_cells`, `family_map`).
      2. `holdout_votes.json` list of matchups with nested `votes` arrays.
      3. `peereval_example_verdicts.json` or generic list of vote dicts / CSV rows with keys:
         `judge` / `judge_model` / `judge_model_id`,
         `model_a` / `response_a_model` / `candidate_a` / `i`,
         `model_b` / `response_b_model` / `candidate_b` / `j`,
         and outcome (`winner` / `preference` / `w_a` & `n` / `y`).
    """
    fmap = dict(family_map or {})
    self_pairs = set(canonical_self_pairs or set())

    # Schema 1: IBM 900K aggregated triples JSON
    if isinstance(payload, dict) and "arena_hard_v2_decisive_cells" in payload:
        fmap.update(payload.get("family_map", {}))
        for j_name, m_name in payload.get("canonical_self_match", []):
            self_pairs.add((str(j_name), str(m_name)))
        candidates = list(payload["arena_hard_v2_models"])
        judges = list(payload["arena_hard_v2_judges"])
        cells = payload["arena_hard_v2_decisive_cells"]

        all_fams = sorted({fmap.get(m, _infer_family_from_name(m)) for m in candidates + judges})
        f2i = {f: idx for idx, f in enumerate(all_fams)}
        c_cand = np.array([f2i[fmap.get(m, _infer_family_from_name(m))] for m in candidates], dtype=np.int32)
        c_judg = np.array([f2i[fmap.get(j, _infer_family_from_name(j))] for j in judges], dtype=np.int32)

        m2i = {m: idx for idx, m in enumerate(candidates)}
        j_self = np.full(len(judges), -1, dtype=np.int32)
        j_targets: list[list[int]] = []
        for k_idx, j_name in enumerate(judges):
            matched_self = -1
            if j_name in m2i:
                matched_self = m2i[j_name]
            else:
                for jj, mm in self_pairs:
                    if jj == j_name and mm in m2i:
                        matched_self = m2i[mm]
                        break
            j_self[k_idx] = matched_self
            if matched_self >= 0:
                j_targets.append([matched_self])
            else:
                j_targets.append([idx for idx in range(len(candidates)) if c_cand[idx] == c_judg[k_idx]])

        tr_k = np.array([int(c["k"]) for c in cells], dtype=np.int32)
        tr_i = np.array([int(c["a_first"]) for c in cells], dtype=np.int32)
        tr_j = np.array([int(c["b_second"]) for c in cells], dtype=np.int32)
        tr_w = np.array([float(c["w_a"]) for c in cells], dtype=np.float64)
        tr_n = np.array([float(c["n"]) for c in cells], dtype=np.float64)
        s_pos = np.ones(len(cells), dtype=np.float64)
        raw_files = payload.get("raw_files", {})
        raw_rows = sum(int(v.get("rows", 0)) for v in raw_files.values()) or int(np.sum(tr_n))
        return HypergraphVoteDataset(
            candidates=candidates,
            judges=judges,
            families=all_fams,
            candidate_blocks=c_cand,
            judge_blocks=c_judg,
            judge_self_candidate=j_self,
            judge_targets=j_targets,
            tr_i=tr_i,
            tr_j=tr_j,
            tr_k=tr_k,
            tr_w=tr_w,
            tr_n=tr_n,
            s_pos=s_pos,
            has_position_info=True,
            total_decisive_votes=int(np.sum(tr_n)),
            total_raw_rows=raw_rows,
        )

    if isinstance(payload, dict) and "votes" in payload and isinstance(payload["votes"], list):
        records = payload["votes"]
    elif isinstance(payload, list):
        records = payload
    else:
        raise ValueError("Unsupported vote payload format; expected list of records or aggregated triples dict.")

    # Schema 2: holdout_votes.json (list of matchups containing nested `votes`)
    if len(records) > 0 and isinstance(records[0], dict) and "votes" in records[0] and "model_a" in records[0]:
        flat_rows: list[tuple[str, str, str, float, float, float]] = []
        raw_count = 0
        for m in records:
            ma = str(m["model_a"])
            mb = str(m["model_b"])
            for v in m["votes"]:
                raw_count += 1
                pref = str(v.get("preference", "")).strip()
                if pref not in ("A", "B", "model_a", "model_b", "1", "0"):
                    continue
                jk = str(v["judge_model_id"])
                win_a = 1.0 if pref in ("A", "model_a", "1") else 0.0
                swapped = bool(v.get("position_swapped", False))
                sp = -1.0 if swapped else 1.0
                flat_rows.append((jk, ma, mb, win_a, 1.0, sp))
        return _build_dataset_from_flat_rows(flat_rows, fmap, self_pairs, has_pos=True, raw_rows=raw_count)

    # Schema 3: Generic flat vote records (CSV rows or JSON dicts)
    flat_rows = []
    has_pos = False
    raw_count = len(records)
    for row in records:
        if not isinstance(row, dict):
            raise ValueError("Each vote record must be a dictionary.")
        jk = str(
            row.get("judge")
            or row.get("judge_model")
            or row.get("judge_model_id")
            or row.get("k")
            or ""
        ).strip()
        ma = str(
            row.get("model_a")
            or row.get("response_a_model")
            or row.get("candidate_a")
            or row.get("a")
            or row.get("i")
            or ""
        ).strip()
        mb = str(
            row.get("model_b")
            or row.get("response_b_model")
            or row.get("candidate_b")
            or row.get("b")
            or row.get("j")
            or ""
        ).strip()
        if not jk or not ma or not mb or ma == mb:
            continue

        for m_key, f_key in [(ma, "family_a"), (mb, "family_b"), (jk, "judge_family")]:
            fv = row.get(f_key)
            if fv is not None and str(fv).strip():
                fmap[m_key] = str(fv).strip()

        # Determine display-order sign s_pos (+1 if model_a shown 1st, -1 if model_b shown 1st, 0 if unknown)
        sp = 0.0
        if "s_pos" in row and row["s_pos"] not in (None, ""):
            sp = float(row["s_pos"])
            if sp != 0.0:
                has_pos = True
        elif "position_swapped" in row and row["position_swapped"] not in (None, ""):
            val = str(row["position_swapped"]).strip().lower()
            swapped = val in ("true", "1", "yes")
            sp = -1.0 if swapped else 1.0
            has_pos = True
        elif "position" in row and row["position"] not in (None, ""):
            # Note: in peereval_example_verdicts.json, response_a_model is ALWAYS the 1st-displayed response
            sp = 1.0
            has_pos = True

        if "w_a" in row and row["w_a"] not in (None, ""):
            w_val = float(row["w_a"])
            n_val = float(row.get("n", 1.0))
            if n_val <= 0:
                continue
            flat_rows.append((jk, ma, mb, w_val, n_val, sp))
            continue

        verdict = str(
            row.get("winner")
            if row.get("winner") is not None
            else (row.get("preference") if row.get("preference") is not None else row.get("verdict", ""))
        ).strip()
        # Match exact candidate names FIRST so numeric model IDs like '0'/'1' never collide with alias codes.
        if verdict == ma:
            win_a = 1.0
        elif verdict == mb:
            win_a = 0.0
        elif verdict in ("A", "A>B", "A>>B", "model_a", "1"):
            win_a = 1.0
        elif verdict in ("B", "B>A", "B>>A", "model_b", "0"):
            win_a = 0.0
        else:
            # Skip ties / invalid verdicts in strict binary logistic models
            continue
        n_val = float(row.get("n", 1.0))
        flat_rows.append((jk, ma, mb, win_a * n_val, n_val, sp))

    return _build_dataset_from_flat_rows(flat_rows, fmap, self_pairs, has_pos=has_pos, raw_rows=raw_count)


def _build_dataset_from_flat_rows(
    flat_rows: list[tuple[str, str, str, float, float, float]],
    fmap: dict[str, str],
    self_pairs: set[tuple[str, str]],
    has_pos: bool,
    raw_rows: int,
) -> HypergraphVoteDataset:
    if not flat_rows:
        raise ValueError("No decisive pairwise evaluations found in input records.")

    cand_set = sorted({r[1] for r in flat_rows} | {r[2] for r in flat_rows})
    judge_only = sorted({r[0] for r in flat_rows} - set(cand_set))
    # Order endogenous judge-candidates identically to candidates first, followed by external-only judges
    judges = [m for m in cand_set if any(r[0] == m for r in flat_rows)]
    if set(judges) == set(cand_set) and not judge_only:
        judges = list(cand_set)
    else:
        judges = sorted({r[0] for r in flat_rows})

    m2i = {m: idx for idx, m in enumerate(cand_set)}
    j2i = {j: idx for idx, j in enumerate(judges)}

    all_fams = sorted({fmap.get(x, _infer_family_from_name(x)) for x in cand_set + judges})
    f2i = {f: idx for idx, f in enumerate(all_fams)}
    c_cand = np.array([f2i[fmap.get(m, _infer_family_from_name(m))] for m in cand_set], dtype=np.int32)
    c_judg = np.array([f2i[fmap.get(j, _infer_family_from_name(j))] for j in judges], dtype=np.int32)

    j_self = np.full(len(judges), -1, dtype=np.int32)
    j_targets: list[list[int]] = []
    for k_idx, j_name in enumerate(judges):
        matched_self = m2i.get(j_name, -1)
        if matched_self < 0:
            for jj, mm in self_pairs:
                if jj == j_name and mm in m2i:
                    matched_self = m2i[mm]
                    break
        j_self[k_idx] = matched_self
        if matched_self >= 0:
            j_targets.append([matched_self])
        else:
            j_targets.append([idx for idx in range(len(cand_set)) if c_cand[idx] == c_judg[k_idx]])

    # Aggregate identical (k, i, j, s_pos) cells for instant O(|cells|) likelihood evaluation
    cell_acc: dict[tuple[int, int, int, float], list[float]] = {}
    for jk, ma, mb, w_a, n_v, sp in flat_rows:
        key = (j2i[jk], m2i[ma], m2i[mb], float(sp))
        cur = cell_acc.get(key)
        if cur is None:
            cell_acc[key] = [w_a, n_v]
        else:
            cur[0] += w_a
            cur[1] += n_v

    keys_sorted = sorted(cell_acc.keys())
    tr_k = np.array([k[0] for k in keys_sorted], dtype=np.int32)
    tr_i = np.array([k[1] for k in keys_sorted], dtype=np.int32)
    tr_j = np.array([k[2] for k in keys_sorted], dtype=np.int32)
    s_pos = np.array([k[3] for k in keys_sorted], dtype=np.float64)
    tr_w = np.array([cell_acc[k][0] for k in keys_sorted], dtype=np.float64)
    tr_n = np.array([cell_acc[k][1] for k in keys_sorted], dtype=np.float64)

    return HypergraphVoteDataset(
        candidates=cand_set,
        judges=judges,
        families=all_fams,
        candidate_blocks=c_cand,
        judge_blocks=c_judg,
        judge_self_candidate=j_self,
        judge_targets=j_targets,
        tr_i=tr_i,
        tr_j=tr_j,
        tr_k=tr_k,
        tr_w=tr_w,
        tr_n=tr_n,
        s_pos=s_pos,
        has_position_info=has_pos,
        total_decisive_votes=int(round(float(np.sum(tr_n)))),
        total_raw_rows=raw_rows,
    )


def aggregate_pairwise_matrices(
    tr_i: np.ndarray,
    tr_j: np.ndarray,
    tr_k: np.ndarray,
    tr_w: np.ndarray,
    tr_n: np.ndarray,
    n_models: int,
    judge_self_candidate: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Aggregate hypergraph triples into raw and diagonal-self-masked pairwise win/count matrices."""
    ti = np.asarray(tr_i, dtype=np.int32)
    tj = np.asarray(tr_j, dtype=np.int32)
    tk = np.asarray(tr_k, dtype=np.int32)
    tw = np.asarray(tr_w, dtype=np.float64)
    tn = np.asarray(tr_n, dtype=np.float64)

    wins_raw = np.zeros((n_models, n_models), dtype=np.float64)
    np.add.at(wins_raw, (ti, tj), tw)
    np.add.at(wins_raw, (tj, ti), tn - tw)
    counts_raw = wins_raw + wins_raw.T

    if judge_self_candidate is None:
        self_cand = tk
    else:
        self_cand = np.asarray(judge_self_candidate, dtype=np.int32)[tk]
    peer_mask = (self_cand != ti) & (self_cand != tj)

    wins_mask = np.zeros((n_models, n_models), dtype=np.float64)
    np.add.at(wins_mask, (ti[peer_mask], tj[peer_mask]), tw[peer_mask])
    np.add.at(wins_mask, (tj[peer_mask], ti[peer_mask]), tn[peer_mask] - tw[peer_mask])
    counts_mask = wins_mask + wins_mask.T
    return wins_raw, counts_raw, wins_mask, counts_mask


# ==============================================================================
# 1 & 2. RANK CENTRALITY: RC-RAW & RC-MASK (NEGAHBAN, OH, & SHAH, 2017)
# ==============================================================================
def rank_centrality_scores(wins_mat: np.ndarray, counts_mat: np.ndarray, reg_eps: float = 1e-3) -> np.ndarray:
    """Negahban, Oh, & Shah (2017) Rank Centrality stationary distribution centered log-scores on 1^perp."""
    n = wins_mat.shape[0]
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    mask = counts_mat > 0
    P_ij = np.where(mask, (wins_mat + reg_eps) / (counts_mat + 2.0 * reg_eps), 0.5)
    np.fill_diagonal(P_ij, 0.0)
    W_adj = mask.astype(np.float64) * counts_mat
    d_max = float(np.max(W_adj.sum(axis=1))) * 1.05 + 1e-9
    Q = (W_adj / d_max) * P_ij.T
    Q = (1.0 - 1e-4) * Q + (1e-4 / n) * np.ones((n, n), dtype=np.float64)
    np.fill_diagonal(Q, 0.0)
    np.fill_diagonal(Q, 1.0 - Q.sum(axis=1))

    pi = np.linalg.solve(np.eye(n, dtype=np.float64) - Q.T + np.ones((n, n), dtype=np.float64), np.ones(n, dtype=np.float64))
    pi = np.maximum(pi, 1e-15)
    pi /= np.sum(pi)
    s = np.log(pi)
    return s - np.mean(s)


def rc_raw_scores(wins_raw: np.ndarray, counts_raw: np.ndarray, reg_eps: float = 1e-3) -> np.ndarray:
    """RC-Raw: Rank Centrality on unmasked pairwise comparison matrix."""
    return rank_centrality_scores(wins_raw, counts_raw, reg_eps=reg_eps)


def rc_mask_scores(wins_mask: np.ndarray, counts_mask: np.ndarray, reg_eps: float = 1e-3) -> np.ndarray:
    """RC-Mask: Rank Centrality on diagonal self-masked pairwise comparison matrix."""
    return rank_centrality_scores(wins_mask, counts_mask, reg_eps=reg_eps)


# ==============================================================================
# 3. MLE-MASK: REGULARIZED BTL MLE ON SELF-MASKED MATRIX (CHEN ET AL., 2019)
# ==============================================================================
def fit_btl_masked_mle(wins_mat: np.ndarray, counts_mat: np.ndarray, l2_reg: float = 1e-2) -> np.ndarray:
    """Standard (bias-unaware) L2-regularized BTL MLE on diagonal-masked aggregated win matrix.

    Solved via exact damped Newton-Raphson on the strictly convex objective:
      min_{theta in 1^perp} -sum_{i<j} [W_{ij} log sigma(theta_i - theta_j) + W_{ji} log sigma(theta_j - theta_i)]
                            + (l2_reg / 2) ||theta||_2^2.
    """
    n = wins_mat.shape[0]
    if n <= 1:
        return np.zeros(n, dtype=np.float64)
    iu, ju = np.triu_indices(n, 1)
    tot = counts_mat[iu, ju]
    active = tot > 0
    if not np.any(active):
        return np.zeros(n, dtype=np.float64)
    i_idx = iu[active]
    j_idx = ju[active]
    w_ij = wins_mat[i_idx, j_idx].astype(np.float64)
    n_ij = tot[active].astype(np.float64)

    reg_H = l2_reg * (np.eye(n - 1, dtype=np.float64) + 1.0)
    th_free = np.zeros(n - 1, dtype=np.float64)

    def eval_nll(tf: np.ndarray) -> float:
        th = np.append(tf, -np.sum(tf))
        p = sigmoid(th[i_idx] - th[j_idx])
        return float(
            -np.sum(w_ij * np.log(np.maximum(p, 1e-15)) + (n_ij - w_ij) * np.log(np.maximum(1.0 - p, 1e-15)))
            + 0.5 * l2_reg * np.sum(th ** 2)
        )

    cur_nll = eval_nll(th_free)
    pair_flat = i_idx * n + j_idx
    for _ in range(20):
        th = np.append(th_free, -np.sum(th_free))
        p = sigmoid(th[i_idx] - th[j_idx])
        res = n_ij * p - w_ij
        g = np.bincount(i_idx, weights=res, minlength=n) - np.bincount(j_idx, weights=res, minlength=n) + l2_reg * th
        g_free = g[:-1] - g[-1]
        if float(np.max(np.abs(g_free))) < 1e-9:
            break

        h_w = n_ij * p * (1.0 - p)
        W_h = np.bincount(pair_flat, weights=h_w, minlength=n * n).reshape((n, n))
        W_h = W_h + W_h.T
        L_h = np.diag(W_h.sum(axis=1)) - W_h
        tmp = L_h[:-1, :] - L_h[-1:, :]
        H_free = (tmp[:, :-1] - tmp[:, -1:]) + reg_H

        try:
            step = np.linalg.solve(H_free, g_free)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(H_free, g_free, rcond=None)[0]

        alpha_ls = 1.0
        while alpha_ls >= 1e-4:
            cand = th_free - alpha_ls * step
            cand_nll = eval_nll(cand)
            if cand_nll <= cur_nll + 1e-10:
                th_free = cand
                cur_nll = cand_nll
                break
            alpha_ls *= 0.5
        else:
            break

    theta = np.append(th_free, -np.sum(th_free))
    return theta - np.mean(theta)


def mle_mask_scores(wins_mask: np.ndarray, counts_mask: np.ndarray, l2_reg: float = 1e-2) -> np.ndarray:
    """MLE-Mask: Self-masked regularized Bradley-Terry-Luce MLE."""
    return fit_btl_masked_mle(wins_mask, counts_mask, l2_reg=l2_reg)


# ==============================================================================
# 4. HODGERANK (JIANG, LIM, YAO, & YE, 2011)
# ==============================================================================
def hodgerank_scores(wins_mat: np.ndarray, counts_mat: np.ndarray, reg_eps: float = 0.5) -> np.ndarray:
    """Jiang, Lim, Yao, & Ye (2011) weighted least-squares HodgeRank on 1^perp:
      min_{s in 1^perp} (1/2) sum_{i != j} W_{ij} (s_i - s_j - Y_{ij})^2,
    with Haldane-Anscombe empirical log-odds Y_{ij} = log((wins_{ij} + reg_eps)/(wins_{ji} + reg_eps))."""
    n = wins_mat.shape[0]
    if n <= 1:
        return np.zeros(n, dtype=np.float64)
    mask = counts_mat > 0
    W = np.where(mask, counts_mat, 0.0).astype(np.float64)
    np.fill_diagonal(W, 0.0)
    Y = np.where(mask, np.log((wins_mat + reg_eps) / (wins_mat.T + reg_eps)), 0.0)
    np.fill_diagonal(Y, 0.0)
    L = np.diag(W.sum(axis=1)) - W
    b = np.sum(W * Y, axis=1)
    A = L + 1e-8 * np.eye(n) + (1.0 / n) * np.ones((n, n))
    s = np.linalg.solve(A, b)
    return s - np.mean(s)


# ==============================================================================
# 5. PEEREVAL-PRD (JING & DU, 2026)
# ==============================================================================
def peereval_prd_scores(
    tr_i: np.ndarray,
    tr_j: np.ndarray,
    tr_k: np.ndarray,
    tr_w: np.ndarray,
    tr_n: np.ndarray,
    n_models: int,
    judge_targets: list[list[int]] | None = None,
    mask_self: bool = True,
    max_iter: int = 500,
    tol: float = 1e-10,
) -> np.ndarray:
    """Jing & Du (2026) PeerEval-PRD iterative peer-reputation judge-weighting estimator."""
    if len(tr_n) == 0 or n_models == 0:
        return np.zeros(n_models, dtype=np.float64)
    ti = np.asarray(tr_i, dtype=np.int32)
    tj = np.asarray(tr_j, dtype=np.int32)
    tk = np.asarray(tr_k, dtype=np.int32)
    tw = np.asarray(tr_w, dtype=np.float64)
    tn = np.asarray(tr_n, dtype=np.float64)

    n_judges = max(int(np.max(tk)) + 1, n_models if judge_targets is None else len(judge_targets))
    if judge_targets is None:
        judge_targets = [[k] for k in range(n_models)]

    if (
        mask_self
        and len(judge_targets) == n_models
        and all(len(t) == 1 and t[0] == idx for idx, t in enumerate(judge_targets))
    ):
        pm = (tk != ti) & (tk != tj)
        ti, tj, tk, tw, tn = ti[pm], tj[pm], tk[pm], tw[pm], tn[pm]
    elif mask_self:
        self_map = np.array([t[0] if len(t) == 1 else -1 for t in judge_targets], dtype=np.int32)
        if len(self_map) < n_judges:
            self_map = np.pad(self_map, (0, n_judges - len(self_map)), constant_values=-1)
        sc = self_map[tk]
        pm = (sc < 0) | ((ti != sc) & (tj != sc))
        ti, tj, tk, tw, tn = ti[pm], tj[pm], tk[pm], tw[pm], tn[pm]

    j_wins = np.zeros((n_judges, n_models), dtype=np.float64)
    j_cnts = np.zeros((n_judges, n_models), dtype=np.float64)
    np.add.at(j_wins, (tk, ti), tw)
    np.add.at(j_cnts, (tk, ti), tn)
    np.add.at(j_wins, (tk, tj), tn - tw)
    np.add.at(j_cnts, (tk, tj), tn)

    has_obs = j_cnts > 0
    rates = np.divide(j_wins, j_cnts, out=np.zeros_like(j_wins), where=has_obs)
    active = [k for k in range(len(judge_targets)) if np.any(has_obs[k]) and len(judge_targets[k]) > 0]
    if not active:
        return np.zeros(n_models, dtype=np.float64)

    w_j = np.zeros(n_judges, dtype=np.float64)
    for k in active:
        w_j[k] = 1.0 / len(active)

    for _ in range(max_iter):
        w_obs = w_j[:, None] * has_obs
        num = (w_obs * rates).sum(axis=0)
        den = w_obs.sum(axis=0)
        scores = np.divide(num, den, out=np.full(n_models, 0.5), where=den > 0)

        j_qual = np.array([float(np.mean(scores[judge_targets[k]])) for k in active], dtype=np.float64)
        lo, hi = float(np.min(j_qual)), float(np.max(j_qual))
        w_new = np.zeros(n_judges, dtype=np.float64)
        if hi - lo < 1e-12:
            for k in active:
                w_new[k] = 1.0 / len(active)
        else:
            sc = (j_qual - lo) / (hi - lo)
            sc_sum = float(np.sum(sc))
            for idx_a, k in enumerate(active):
                w_new[k] = sc[idx_a] / sc_sum if sc_sum > 0 else 1.0 / len(active)
        if float(np.max(np.abs(w_new - w_j))) < tol:
            w_j = w_new
            break
        w_j = w_new

    w_obs = w_j[:, None] * has_obs
    den = w_obs.sum(axis=0)
    scores = np.divide((w_obs * rates).sum(axis=0), den, out=np.full(n_models, 0.5), where=den > 0)
    return scores - np.mean(scores)


# ==============================================================================
# 6 & 8. BD-MLE AND BD-MLE+POS (FAST EXACT DAMPED NEWTON SOLVER)
# ==============================================================================
def _solve_bd_mle_core(
    tr_i: np.ndarray,
    tr_j: np.ndarray,
    tr_k: np.ndarray,
    tr_w: np.ndarray,
    tr_n: np.ndarray,
    c_candidates: np.ndarray,
    c_judges: np.ndarray | None = None,
    judge_self_candidate: np.ndarray | None = None,
    s_pos: np.ndarray | None = None,
    include_pos: bool = False,
    estimate_alpha: bool = True,
    estimate_beta: bool | None = None,
    nonself_homophily: bool = False,
    offset: np.ndarray | None = None,
    l2_reg: float = 1e-2,
    estimator_label: str = "BD-MLE",
) -> BDMLEResult:
    """Exact damped Newton-Raphson solver for BD-MLE and BD-MLE+Pos via sparse Laplacian Hessian assembly."""
    ti = np.asarray(tr_i, dtype=np.int32)
    tj = np.asarray(tr_j, dtype=np.int32)
    tk = np.asarray(tr_k, dtype=np.int32)
    tw = np.asarray(tr_w, dtype=np.float64)
    tn = np.asarray(tr_n, dtype=np.float64)
    c_cand = np.asarray(c_candidates, dtype=np.int32)
    n = len(c_cand)
    if n <= 1:
        return BDMLEResult(theta=np.zeros(n), alpha=np.zeros(n), beta=0.0, delta_pos=0.0 if include_pos else None)

    if c_judges is None:
        c_judg = c_cand
        n_judges = n
    else:
        c_judg = np.asarray(c_judges, dtype=np.int32)
        n_judges = len(c_judg)

    if judge_self_candidate is None:
        if n_judges == n:
            self_map = np.arange(n, dtype=np.int32)
        else:
            self_map = np.full(n_judges, -1, dtype=np.int32)
    else:
        self_map = np.asarray(judge_self_candidate, dtype=np.int32)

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

    s_p = np.zeros(len(tn), dtype=np.float64) if s_pos is None else np.asarray(s_pos, dtype=np.float64)
    off = np.zeros(len(tn), dtype=np.float64) if offset is None else np.asarray(offset, dtype=np.float64)

    # Auto-detect Theorem 1(b) singleton/zero-support non-identifiability when estimate_beta is None
    if estimate_beta is None:
        if not np.any(s_hom != 0.0):
            use_beta = False
        elif (
            estimate_alpha
            and not nonself_homophily
            and n_judges == n
            and len(set(int(b) for b in c_cand)) == n
            and np.all(self_map == np.arange(n))
        ):
            # Singleton blocks K = n => s_hom === s_self identically (Theorem 1(b))
            use_beta = False
        else:
            use_beta = True
    else:
        use_beta = bool(estimate_beta)

    use_alpha = bool(estimate_alpha)
    use_pos = bool(include_pos)

    # Parameter layout in reduced Schur coordinates q = [theta_free (n-1), optional beta (1), optional dpos (1)]
    # while alpha in R^{n_judges} has strictly diagonal Hessian H_{alpha,alpha} and is eliminated exactly via Schur complement!
    q_cur = n - 1
    q_beta = q_cur if use_beta else -1
    if use_beta:
        q_cur += 1
    q_pos = q_cur if use_pos else -1
    if use_pos:
        q_cur += 1
    q_dim = q_cur
    dim = q_dim + (n_judges if use_alpha else 0)

    q_vec = np.zeros(q_dim, dtype=np.float64)
    al_vec = np.zeros(n_judges, dtype=np.float64)
    reg_H_theta = l2_reg * (np.eye(n - 1, dtype=np.float64) + 1.0)
    pair_flat = ti * n + tj

    self_nz = np.nonzero(s_self != 0.0)[0]
    ti_snz = ti[self_nz]
    tj_snz = tj[self_nz]
    tk_snz = tk[self_nz]
    ss_snz = s_self[self_nz]
    sh_snz = s_hom[self_nz]
    sp_snz = s_p[self_nz]
    ik_snz = ti_snz * n_judges + tk_snz
    jk_snz = tj_snz * n_judges + tk_snz

    def unpack(qv: np.ndarray, av: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, float]:
        th = np.append(qv[: n - 1], -np.sum(qv[: n - 1]))
        be = float(qv[q_beta]) if use_beta else 0.0
        dp = float(qv[q_pos]) if use_pos else 0.0
        return th, av, be, dp

    def eval_nll(qv: np.ndarray, av: np.ndarray) -> float:
        th, al, be, dp = unpack(qv, av)
        eta = (th[ti] - th[tj]) + off
        if use_alpha and len(self_nz) > 0:
            eta[self_nz] += al[tk_snz] * ss_snz
        if use_beta:
            eta = eta + be * s_hom
        if use_pos:
            eta = eta + dp * s_p
        p = sigmoid(eta)
        nll = -float(np.sum(tw * np.log(np.maximum(p, 1e-15)) + (tn - tw) * np.log(np.maximum(1.0 - p, 1e-15))))
        reg = float(np.sum(th ** 2))
        if use_alpha:
            reg += float(np.sum(al ** 2))
        if use_beta:
            reg += be ** 2
        if use_pos:
            reg += dp ** 2
        return nll + 0.5 * l2_reg * reg

    cur_nll = eval_nll(q_vec, al_vec)
    grad_norm = 0.0
    converged = False

    for _ in range(22):
        th, al, be, dp = unpack(q_vec, al_vec)
        eta = (th[ti] - th[tj]) + off
        if use_alpha and len(self_nz) > 0:
            eta[self_nz] += al[tk_snz] * ss_snz
        if use_beta:
            eta = eta + be * s_hom
        if use_pos:
            eta = eta + dp * s_p
        p = sigmoid(eta)
        res = tn * p - tw

        gq = np.zeros(q_dim, dtype=np.float64)
        g_th = np.bincount(ti, weights=res, minlength=n) - np.bincount(tj, weights=res, minlength=n) + l2_reg * th
        gq[: n - 1] = g_th[:-1] - g_th[-1]
        if use_beta:
            gq[q_beta] = float(np.dot(res, s_hom)) + l2_reg * be
        if use_pos:
            gq[q_pos] = float(np.dot(res, s_p)) + l2_reg * dp

        if use_alpha:
            if len(self_nz) > 0:
                ga = np.bincount(tk_snz, weights=res[self_nz] * ss_snz, minlength=n_judges) + l2_reg * al
            else:
                ga = l2_reg * al
            grad_norm = max(float(np.max(np.abs(gq))), float(np.max(np.abs(ga))))
        else:
            ga = np.zeros(0, dtype=np.float64)
            grad_norm = float(np.max(np.abs(gq)))

        if grad_norm < 1e-8:
            converged = True
            break

        h_w = tn * p * (1.0 - p)
        Hqq = np.zeros((q_dim, q_dim), dtype=np.float64)

        W_ij = np.bincount(pair_flat, weights=h_w, minlength=n * n).reshape((n, n))
        W_sym = W_ij + W_ij.T
        L_tt = np.diag(W_sym.sum(axis=1)) - W_sym
        tmp = L_tt[:-1, :] - L_tt[-1:, :]
        Hqq[: n - 1, : n - 1] = (tmp[:, :-1] - tmp[:, -1:]) + reg_H_theta

        if use_beta:
            hh = h_w * s_hom
            H_tb_full = np.bincount(ti, weights=hh, minlength=n) - np.bincount(tj, weights=hh, minlength=n)
            H_tb = H_tb_full[:-1] - H_tb_full[-1]
            Hqq[: n - 1, q_beta] = H_tb
            Hqq[q_beta, : n - 1] = H_tb
            Hqq[q_beta, q_beta] = float(np.dot(h_w, s_hom ** 2)) + l2_reg

        if use_pos:
            hp = h_w * s_p
            H_tp_full = np.bincount(ti, weights=hp, minlength=n) - np.bincount(tj, weights=hp, minlength=n)
            H_tp = H_tp_full[:-1] - H_tp_full[-1]
            Hqq[: n - 1, q_pos] = H_tp
            Hqq[q_pos, : n - 1] = H_tp
            Hqq[q_pos, q_pos] = float(np.dot(h_w, s_p ** 2)) + l2_reg
            if use_beta:
                h_bp = float(np.dot(h_w, s_hom * s_p))
                Hqq[q_beta, q_pos] = h_bp
                Hqq[q_pos, q_beta] = h_bp

        if use_alpha and len(self_nz) > 0:
            hw_snz = h_w[self_nz]
            hs_snz = hw_snz * ss_snz
            Hqa = np.zeros((q_dim, n_judges), dtype=np.float64)
            H_ta_full = (
                np.bincount(ik_snz, weights=hs_snz, minlength=n * n_judges).reshape((n, n_judges))
                - np.bincount(jk_snz, weights=hs_snz, minlength=n * n_judges).reshape((n, n_judges))
            )
            Hqa[: n - 1, :] = H_ta_full[:-1, :] - H_ta_full[-1:, :]
            if use_beta:
                Hqa[q_beta, :] = np.bincount(tk_snz, weights=hs_snz * sh_snz, minlength=n_judges)
            if use_pos:
                Hqa[q_pos, :] = np.bincount(tk_snz, weights=hs_snz * sp_snz, minlength=n_judges)

            inv_Haa = 1.0 / (np.bincount(tk_snz, weights=hw_snz * (ss_snz ** 2), minlength=n_judges) + l2_reg)
            Hqa_scaled = Hqa * inv_Haa[None, :]
            H_schur = Hqq - (Hqa_scaled @ Hqa.T)
            g_schur = gq - (Hqa_scaled @ ga)
            try:
                step_q = np.linalg.solve(H_schur, g_schur)
            except np.linalg.LinAlgError:
                step_q = np.linalg.lstsq(H_schur + 1e-8 * np.eye(q_dim), g_schur, rcond=None)[0]
            step_a = inv_Haa * (ga - (Hqa.T @ step_q))
        else:
            try:
                step_q = np.linalg.solve(Hqq, gq)
            except np.linalg.LinAlgError:
                step_q = np.linalg.lstsq(Hqq + 1e-8 * np.eye(q_dim), gq, rcond=None)[0]
            step_a = al / 1.0 if use_alpha else np.zeros(0, dtype=np.float64)

        step_ls = 1.0
        while step_ls >= 1e-4:
            cand_q = q_vec - step_ls * step_q
            cand_a = (al_vec - step_ls * step_a) if use_alpha else al_vec
            cand_nll = eval_nll(cand_q, cand_a)
            if cand_nll <= cur_nll + 1e-10:
                q_vec = cand_q
                al_vec = cand_a
                cur_nll = cand_nll
                break
            step_ls *= 0.5
        else:
            break

    th_f, al_f, be_f, dp_f = unpack(q_vec, al_vec)
    th_f = th_f - np.mean(th_f)
    return BDMLEResult(
        theta=th_f,
        alpha=al_f,
        beta=be_f if use_beta else None,
        delta_pos=dp_f if use_pos else None,
        B_matrix=None,
        nll=cur_nll,
        grad_norm=grad_norm,
        converged=converged or (grad_norm < 1e-5),
        estimator=estimator_label,
    )


def fit_bd_mle(
    tr_i: np.ndarray,
    tr_j: np.ndarray,
    tr_k: np.ndarray,
    tr_w: np.ndarray,
    tr_n: np.ndarray,
    c_candidates: np.ndarray,
    c_judges: np.ndarray | None = None,
    judge_self_candidate: np.ndarray | None = None,
    estimate_alpha: bool = True,
    estimate_beta: bool | None = None,
    nonself_homophily: bool = False,
    offset: np.ndarray | None = None,
    l2_reg: float = 1e-2,
) -> BDMLEResult:
    """Fit scalar Bias-Decomposed Hypergraph MLE (BD-MLE)."""
    return _solve_bd_mle_core(
        tr_i=tr_i,
        tr_j=tr_j,
        tr_k=tr_k,
        tr_w=tr_w,
        tr_n=tr_n,
        c_candidates=c_candidates,
        c_judges=c_judges,
        judge_self_candidate=judge_self_candidate,
        s_pos=None,
        include_pos=False,
        estimate_alpha=estimate_alpha,
        estimate_beta=estimate_beta,
        nonself_homophily=nonself_homophily,
        offset=offset,
        l2_reg=l2_reg,
        estimator_label="BD-MLE",
    )


def bd_mle_scores(
    tr_i: np.ndarray,
    tr_j: np.ndarray,
    tr_k: np.ndarray,
    tr_w: np.ndarray,
    tr_n: np.ndarray,
    c_candidates: np.ndarray,
    estimate_alpha: bool = True,
    l2_reg: float = 1e-2,
) -> np.ndarray:
    """Convenience wrapper returning centered BD-MLE latent quality scores theta."""
    return fit_bd_mle(
        tr_i, tr_j, tr_k, tr_w, tr_n, c_candidates, estimate_alpha=estimate_alpha, l2_reg=l2_reg
    ).theta


def fit_bd_mle_pos(
    tr_i: np.ndarray,
    tr_j: np.ndarray,
    tr_k: np.ndarray,
    tr_w: np.ndarray,
    tr_n: np.ndarray,
    s_pos: np.ndarray,
    c_candidates: np.ndarray,
    c_judges: np.ndarray | None = None,
    judge_self_candidate: np.ndarray | None = None,
    estimate_alpha: bool = True,
    estimate_beta: bool | None = None,
    nonself_homophily: bool = False,
    l2_reg: float = 1e-2,
) -> BDMLEResult:
    """Fit position-bias-coupled Bias-Decomposed Hypergraph MLE (BD-MLE+Pos)."""
    return _solve_bd_mle_core(
        tr_i=tr_i,
        tr_j=tr_j,
        tr_k=tr_k,
        tr_w=tr_w,
        tr_n=tr_n,
        c_candidates=c_candidates,
        c_judges=c_judges,
        judge_self_candidate=judge_self_candidate,
        s_pos=s_pos,
        include_pos=True,
        estimate_alpha=estimate_alpha,
        estimate_beta=estimate_beta,
        nonself_homophily=nonself_homophily,
        offset=None,
        l2_reg=l2_reg,
        estimator_label="BD-MLE+Pos",
    )


def bd_mle_pos_scores(
    tr_i: np.ndarray,
    tr_j: np.ndarray,
    tr_k: np.ndarray,
    tr_w: np.ndarray,
    tr_n: np.ndarray,
    s_pos: np.ndarray,
    c_candidates: np.ndarray,
    estimate_alpha: bool = True,
    l2_reg: float = 1e-2,
) -> np.ndarray:
    """Convenience wrapper returning centered BD-MLE+Pos latent quality scores theta."""
    return fit_bd_mle_pos(
        tr_i, tr_j, tr_k, tr_w, tr_n, s_pos, c_candidates, estimate_alpha=estimate_alpha, l2_reg=l2_reg
    ).theta


# ==============================================================================
# 7. MATRIX-BD-MLE (DIRECTED COALITION AFFINITY MATRIX WITH NEUTRALITY ANCHOR)
# ==============================================================================
def fit_matrix_bd_mle(
    tr_i: np.ndarray,
    tr_j: np.ndarray,
    tr_k: np.ndarray,
    tr_w: np.ndarray,
    tr_n: np.ndarray,
    c_candidates: np.ndarray,
    K: int | None = None,
    c_judges: np.ndarray | None = None,
    judge_self_candidate: np.ndarray | None = None,
    l2_reg: float = 1e-2,
    l_anchor: float = 50.0,
) -> BDMLEResult:
    """Matrix-BD-MLE estimating K(K-1) directed block-affinity parameters B_{a,b}
    (fixing B_{a, K-1} = 0 per judge block a and anchoring outgroup-mean neutrality
    sum_{a != b} (B_{a,b} - mean_{d != a} B_{a,d}) = 0 so column-mean shifts remain
    orthogonal to candidate block quality theta in 1^perp)."""
    ti = np.asarray(tr_i, dtype=np.int32)
    tj = np.asarray(tr_j, dtype=np.int32)
    tk = np.asarray(tr_k, dtype=np.int32)
    tw = np.asarray(tr_w, dtype=np.float64)
    tn = np.asarray(tr_n, dtype=np.float64)
    c_cand = np.asarray(c_candidates, dtype=np.int32)
    n = len(c_cand)
    c_judg = c_cand if c_judges is None else np.asarray(c_judges, dtype=np.int32)
    n_judges = len(c_judg)

    # Remap blocks contiguously to 0..K_eff-1
    all_blocks = sorted(set(int(b) for b in c_cand) | set(int(b) for b in c_judg))
    K_eff = len(all_blocks) if K is None else int(K)
    if K is None:
        b2i = {b: idx for idx, b in enumerate(all_blocks)}
        ci = np.array([b2i[int(b)] for b in c_cand[ti]], dtype=np.int32)
        cj = np.array([b2i[int(b)] for b in c_cand[tj]], dtype=np.int32)
        ck = np.array([b2i[int(b)] for b in c_judg[tk]], dtype=np.int32)
    else:
        ci, cj, ck = c_cand[ti], c_cand[tj], c_judg[tk]

    if K_eff <= 1 or n <= 1:
        res = fit_bd_mle(ti, tj, tk, tw, tn, c_cand, c_judges=c_judg, judge_self_candidate=judge_self_candidate, l2_reg=l2_reg)
        res.estimator = "Matrix-BD-MLE"
        return res

    if judge_self_candidate is None:
        self_map = np.arange(n, dtype=np.int32) if n_judges == n else np.full(n_judges, -1, dtype=np.int32)
    else:
        self_map = np.asarray(judge_self_candidate, dtype=np.int32)
    sc_row = self_map[tk]
    s_self = ((sc_row >= 0) & (ti == sc_row)).astype(np.float64) - ((sc_row >= 0) & (tj == sc_row)).astype(np.float64)

    n_b_params = K_eff * (K_eff - 1)
    dim = (n - 1) + n_judges + n_b_params

    idx_pos = np.where(ci < K_eff - 1, ck * (K_eff - 1) + ci, -1)
    idx_neg = np.where(cj < K_eff - 1, ck * (K_eff - 1) + cj, -1)
    valid_pos = idx_pos >= 0
    valid_neg = idx_neg >= 0

    M_anc = np.zeros((K_eff, n_b_params), dtype=np.float64)
    for a in range(K_eff):
        row_vecs = np.zeros((K_eff, n_b_params), dtype=np.float64)
        for d in range(K_eff - 1):
            row_vecs[d, a * (K_eff - 1) + d] = 1.0
        others = [d for d in range(K_eff) if d != a]
        mean_out_a = np.mean(row_vecs[others], axis=0)
        for b in range(K_eff):
            if a != b:
                M_anc[b] += (row_vecs[b] - mean_out_a) / float(K_eff - 1)
    Q_anc = l_anchor * (M_anc.T @ M_anc)

    def obj_grad(x: np.ndarray) -> tuple[float, np.ndarray]:
        th = np.append(x[: n - 1], -np.sum(x[: n - 1]))
        al = x[n - 1 : n - 1 + n_judges]
        b_vec = x[n - 1 + n_judges :]
        b_term = np.zeros(len(tn), dtype=np.float64)
        b_term[valid_pos] += b_vec[idx_pos[valid_pos]]
        b_term[valid_neg] -= b_vec[idx_neg[valid_neg]]

        eta = (th[ti] - th[tj]) + al[tk] * s_self + b_term
        p = sigmoid(eta)
        nll = -float(np.sum(tw * np.log(np.maximum(p, 1e-15)) + (tn - tw) * np.log(np.maximum(1.0 - p, 1e-15))))
        nll += 0.5 * l2_reg * (float(np.sum(th ** 2)) + float(np.sum(al ** 2)) + float(np.sum(b_vec ** 2)))
        nll += 0.5 * float(b_vec @ Q_anc @ b_vec)

        res = tn * p - tw
        g_th = np.bincount(ti, weights=res, minlength=n) - np.bincount(tj, weights=res, minlength=n) + l2_reg * th
        g_al = np.bincount(tk, weights=res * s_self, minlength=n_judges) + l2_reg * al
        g_b = (
            np.bincount(idx_pos[valid_pos], weights=res[valid_pos], minlength=n_b_params)
            - np.bincount(idx_neg[valid_neg], weights=res[valid_neg], minlength=n_b_params)
            + l2_reg * b_vec
            + (Q_anc @ b_vec)
        )
        return float(nll), np.concatenate([g_th[:-1] - g_th[-1], g_al, g_b])

    sol = minimize(obj_grad, np.zeros(dim, dtype=np.float64), jac=True, method="L-BFGS-B", options={"maxiter": 120, "gtol": 1e-6})
    th = np.append(sol.x[: n - 1], -np.sum(sol.x[: n - 1]))
    th = th - np.mean(th)
    al = sol.x[n - 1 : n - 1 + n_judges]
    b_vec = sol.x[n - 1 + n_judges :]
    B_mat = np.zeros((K_eff, K_eff), dtype=np.float64)
    for a in range(K_eff):
        B_mat[a, : K_eff - 1] = b_vec[a * (K_eff - 1) : (a + 1) * (K_eff - 1)]

    # Gauge-invariant mean same-family vs cross-family excess across all K_eff rows
    # (invariant to the zero-anchored reference column B_mat[:, K_eff - 1] == 0).
    if K_eff >= 2:
        row_homophily = [
            float(B_mat[a, a] - np.mean([B_mat[a, b] for b in range(K_eff) if b != a]))
            for a in range(K_eff)
        ]
        beta_scalar = float(np.mean(row_homophily))
    else:
        beta_scalar = 0.0

    return BDMLEResult(
        theta=th,
        alpha=al,
        beta=beta_scalar,
        delta_pos=None,
        B_matrix=B_mat,
        nll=float(sol.fun),
        grad_norm=float(np.max(np.abs(sol.jac))),
        converged=bool(sol.success),
        estimator="Matrix-BD-MLE",
    )


def matrix_bd_mle_scores(
    tr_i: np.ndarray,
    tr_j: np.ndarray,
    tr_k: np.ndarray,
    tr_w: np.ndarray,
    tr_n: np.ndarray,
    c_candidates: np.ndarray,
    K: int | None = None,
    l2_reg: float = 1e-2,
    l_anchor: float = 50.0,
) -> np.ndarray:
    """Convenience wrapper returning centered Matrix-BD-MLE latent quality scores theta."""
    return fit_matrix_bd_mle(
        tr_i, tr_j, tr_k, tr_w, tr_n, c_candidates, K=K, l2_reg=l2_reg, l_anchor=l_anchor
    ).theta


# ==============================================================================
# UNIFIED 8-ESTIMATOR DISPATCHER
# ==============================================================================
def fit_all_estimators(
    dataset: HypergraphVoteDataset,
    l2_reg: float = 1e-2,
    include_matrix_bd: bool = True,
) -> dict[str, Any]:
    """Run all 8 peer-evaluation estimators on a parsed `HypergraphVoteDataset`."""
    n = len(dataset.candidates)
    w_raw, c_raw, w_mask, c_mask = aggregate_pairwise_matrices(
        dataset.tr_i,
        dataset.tr_j,
        dataset.tr_k,
        dataset.tr_w,
        dataset.tr_n,
        n_models=n,
        judge_self_candidate=dataset.judge_self_candidate,
    )

    s_rc_raw = rc_raw_scores(w_raw, c_raw)
    s_rc_mask = rc_mask_scores(w_mask, c_mask)
    s_mle_mask = mle_mask_scores(w_mask, c_mask, l2_reg=l2_reg)
    s_hodge = hodgerank_scores(w_mask, c_mask)
    s_prd = peereval_prd_scores(
        dataset.tr_i,
        dataset.tr_j,
        dataset.tr_k,
        dataset.tr_w,
        dataset.tr_n,
        n_models=n,
        judge_targets=dataset.judge_targets,
        mask_self=True,
    )
    res_bd = fit_bd_mle(
        dataset.tr_i,
        dataset.tr_j,
        dataset.tr_k,
        dataset.tr_w,
        dataset.tr_n,
        c_candidates=dataset.candidate_blocks,
        c_judges=dataset.judge_blocks,
        judge_self_candidate=dataset.judge_self_candidate,
        estimate_alpha=True,
        l2_reg=l2_reg,
    )
    res_bd_pos = fit_bd_mle_pos(
        dataset.tr_i,
        dataset.tr_j,
        dataset.tr_k,
        dataset.tr_w,
        dataset.tr_n,
        s_pos=dataset.s_pos,
        c_candidates=dataset.candidate_blocks,
        c_judges=dataset.judge_blocks,
        judge_self_candidate=dataset.judge_self_candidate,
        estimate_alpha=True,
        l2_reg=l2_reg,
    )

    scores: dict[str, np.ndarray] = {
        "RC-Raw": s_rc_raw,
        "RC-Mask": s_rc_mask,
        "MLE-Mask": s_mle_mask,
        "HodgeRank": s_hodge,
        "PeerEval-PRD": s_prd,
        "BD-MLE": res_bd.theta,
        "BD-MLE+Pos": res_bd_pos.theta,
    }
    res_mbd: BDMLEResult | None = None
    if include_matrix_bd:
        res_mbd = fit_matrix_bd_mle(
            dataset.tr_i,
            dataset.tr_j,
            dataset.tr_k,
            dataset.tr_w,
            dataset.tr_n,
            c_candidates=dataset.candidate_blocks,
            c_judges=dataset.judge_blocks,
            judge_self_candidate=dataset.judge_self_candidate,
            l2_reg=l2_reg,
        )
        scores["Matrix-BD-MLE"] = res_mbd.theta

    return {
        "scores": scores,
        "bd_mle_result": res_bd,
        "bd_mle_pos_result": res_bd_pos,
        "matrix_bd_mle_result": res_mbd,
        "pairwise_matrices": {
            "wins_raw": w_raw,
            "counts_raw": c_raw,
            "wins_mask": w_mask,
            "counts_mask": c_mask,
        },
    }


# ==============================================================================
# STOCHASTIC BLOCK HYPERGRAPH GENERATIVE MODEL (FOR REPRODUCIBLE SIMULATIONS)
# ==============================================================================
def build_sbm_peer_environment(
    sizes: list[int],
    block_means: list[float],
    alpha_range: tuple[float, float] = (0.40, 1.20),
) -> tuple[int, np.ndarray, np.ndarray, np.ndarray]:
    """Construct exact Stochastic Block Peer-Evaluation Environment matching the paper."""
    n = sum(sizes)
    c = np.concatenate([np.full(s, idx, dtype=np.int32) for idx, s in enumerate(sizes)])
    theta = np.concatenate(
        [
            block_means[idx] + (np.linspace(-0.04, 0.04, s) if s > 1 else np.array([0.0]))
            for idx, s in enumerate(sizes)
        ]
    )
    theta -= np.mean(theta)
    alpha = np.linspace(alpha_range[0], alpha_range[1], n) if alpha_range[1] > 0 else np.zeros(n)
    return n, c, theta, alpha


_SBM_PROB_CACHE: dict[tuple[int, bytes, float, float, bool], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}


def draw_hypergraph_outcomes(
    rng: np.random.Generator,
    c: np.ndarray,
    theta: np.ndarray,
    alpha: np.ndarray,
    beta: float,
    p_in: float,
    tau_ratio: float,
    total_comparisons: int,
    include_self: bool = True,
    gamma: float = 0.0,
    m_pub: np.ndarray | None = None,
) -> dict[str, Any]:
    """Sample `total_comparisons` hypergraph evaluations (k, i, j) (i < j) from weights A_{ki} * A_{kj}."""
    c_arr = np.asarray(c, dtype=np.int32)
    n = len(c_arr)
    if n <= 64:
        cache_key = (n, c_arr.tobytes(), float(p_in), float(tau_ratio), bool(include_self))
        cached = _SBM_PROB_CACHE.get(cache_key)
        if cached is None:
            p_out = p_in * tau_ratio
            A = np.where(c_arr[:, None] == c_arr[None, :], p_in, p_out)
            np.fill_diagonal(A, p_in if include_self else 0.0)
            iu, ju = np.triu_indices(n, 1)
            flat_w = (A[:, iu] * A[:, ju]).ravel()
            flat_probs = flat_w / np.sum(flat_w)
            cached = (iu, ju, flat_probs)
            if len(_SBM_PROB_CACHE) < 64:
                _SBM_PROB_CACHE[cache_key] = cached
        iu, ju, flat_probs = cached
        n_pairs = len(iu)
        counts_flat = rng.multinomial(total_comparisons, flat_probs)
        nz = np.nonzero(counts_flat)[0]
        tr_k = (nz // n_pairs).astype(np.int32)
        pair_idx = nz % n_pairs
        tr_i = iu[pair_idx].astype(np.int32)
        tr_j = ju[pair_idx].astype(np.int32)
        tr_n = counts_flat[nz]
    else:
        # Exact O(M)-time two-stage hypergraph multinomial sampler for large n > 64:
        # Marginal judge weight W_k = sum_{i<j} A_{ki} A_{kj} = 0.5 * ((sum_z A_{kz})^2 - sum_z A_{kz}^2),
        # and conditioned on k, unordered pair {i, j} (i < j) has exact density proportional to A_{ki} A_{kj}
        # when drawing u, v ~ A_{k,.} / sum(A_{k,.}) conditioned on u != v.
        p_out = p_in * tau_ratio
        A = np.where(c_arr[:, None] == c_arr[None, :], p_in, p_out)
        np.fill_diagonal(A, p_in if include_self else 0.0)
        row_s = A.sum(axis=1)
        row_sq = (A ** 2).sum(axis=1)
        W_k = 0.5 * (row_s ** 2 - row_sq)
        P_row = A / row_s[:, None]
        cdf_rows = np.cumsum(P_row, axis=1)
        cdf_rows[:, -1] = 1.0

        m_per_k = rng.multinomial(total_comparisons, W_k / np.sum(W_k))
        k_draws = np.repeat(np.arange(n, dtype=np.int32), m_per_k)
        rem = len(k_draws)
        u_out = np.empty(rem, dtype=np.int32)
        v_out = np.empty(rem, dtype=np.int32)
        active_idx = np.arange(rem)
        while len(active_idx) > 0:
            kd = k_draws[active_idx]
            cdfs = cdf_rows[kd]
            r1 = rng.random(len(active_idx))[:, None]
            r2 = rng.random(len(active_idx))[:, None]
            u_c = np.argmax(cdfs >= r1, axis=1).astype(np.int32)
            v_c = np.argmax(cdfs >= r2, axis=1).astype(np.int32)
            diff_mask = u_c != v_c
            acc_idx = active_idx[diff_mask]
            u_out[acc_idx] = u_c[diff_mask]
            v_out[acc_idx] = v_c[diff_mask]
            active_idx = active_idx[~diff_mask]

        ii = np.minimum(u_out, v_out)
        jj = np.maximum(u_out, v_out)
        keys = k_draws.astype(np.int64) * (n * n) + ii.astype(np.int64) * n + jj.astype(np.int64)
        uniq_keys, tr_n = np.unique(keys, return_counts=True)
        tr_k = (uniq_keys // (n * n)).astype(np.int32)
        tr_i = ((uniq_keys // n) % n).astype(np.int32)
        tr_j = (uniq_keys % n).astype(np.int32)

    s_self = (tr_i == tr_k).astype(np.float64) - (tr_j == tr_k).astype(np.float64)
    s_hom = (c[tr_i] == c[tr_k]).astype(np.float64) - (c[tr_j] == c[tr_k]).astype(np.float64)
    eta = (theta[tr_i] - theta[tr_j]) + alpha[tr_k] * s_self + beta * s_hom
    if gamma != 0.0 and m_pub is not None:
        eta = eta + gamma * (m_pub[tr_i] - m_pub[tr_j])
    probs = sigmoid(eta)
    tr_w = rng.binomial(tr_n, probs)

    wins_raw = np.zeros((n, n), dtype=np.float64)
    np.add.at(wins_raw, (tr_i, tr_j), tr_w)
    np.add.at(wins_raw, (tr_j, tr_i), tr_n - tr_w)
    counts_raw = wins_raw + wins_raw.T

    peer_mask = (tr_k != tr_i) & (tr_k != tr_j)
    wins_mask = np.zeros((n, n), dtype=np.float64)
    np.add.at(wins_mask, (tr_i[peer_mask], tr_j[peer_mask]), tr_w[peer_mask])
    np.add.at(wins_mask, (tr_j[peer_mask], tr_i[peer_mask]), tr_n[peer_mask] - tr_w[peer_mask])
    counts_mask = wins_mask + wins_mask.T

    return {
        "tr_i": tr_i,
        "tr_j": tr_j,
        "tr_k": tr_k,
        "tr_w": tr_w.astype(np.float64),
        "tr_n": tr_n.astype(np.float64),
        "peer_mask": peer_mask,
        "wins_raw": wins_raw,
        "counts_raw": counts_raw,
        "wins_mask": wins_mask,
        "counts_mask": counts_mask,
    }
