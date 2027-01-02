# PeerEval Debiaser (`peereval-debiaser`)

[![PyPI version](https://img.shields.io/pypi/v/peereval-debiaser.svg)](https://pypi.org/project/peereval-debiaser/)
[![License: MIT](https://img.shields.io/badge/License-MIT-emerald.svg)](https://opensource.org/licenses/MIT)
[![Live Leaderboard](https://img.shields.io/badge/%F0%9F%A4%97%20HF%20Space-LLM%20Judge%20Audit-blue)](https://huggingface.co/spaces/wonbrand/peereval-llm-judge-audit)

**Spectral and Block-Homophily Thresholds, Identifiability Diagnostics, and Bias-Decomposed Hypergraph MLE for Endogenous Peer-Evaluation Graphs**

- **Product & Interactive Docs:** [`https://wonbrand.co.kr/peereval/`](https://wonbrand.co.kr/peereval/)
- **Live HuggingFace Space Leaderboard:** [`wonbrand/peereval-llm-judge-audit`](https://huggingface.co/spaces/wonbrand/peereval-llm-judge-audit)
- **GitHub Repository:** [`wonbrand107-tech/peereval-debiaser`](https://github.com/wonbrand107-tech/peereval-debiaser)
- **Zenodo Permanent Archive DOI:** [`10.5281/zenodo.25691791`](https://doi.org/10.5281/zenodo.25691791)
- **License:** MIT ([LICENSE](LICENSE))
- **Formal Verification Reference:** Lean 4.37.1 (`61` declarations, `0 sorry`, `0` custom axioms)
- **Empirical Scale:** `939,499` IBM LLM-judge rows (`858,099` decisive) + `4,196` round-robin holdout votes + `9,910` LMArena human votes / `800` crowd battles

---

## 1. Overview & Mathematical Model

When evaluated candidates simultaneously serve as one another's judges (e.g., multi-LLM leaderboards, academic peer review, committee rankings), **merely forbidding direct self-votes (`k not in {i, j}`) or reweighting judges by iterative peer reputation does not guarantee asymptotic truth recovery**.

Under an endogenous $3$-uniform peer-evaluation hypergraph over $n$ agents partitioned into $K$ affiliation/developer blocks $C_1, \dots, C_K$ of sizes $n_1, \dots, n_K$, judge $k$ comparing $(i, j)$ at round $t$ follows:

$$\operatorname{logit}\,\mathbb{P}_k\!\left(i \succ j \mid \mathbf{m}^{(t)}\right) = (\theta_i^* - \theta_j^*) + \alpha_k^* s_k^{\mathrm{self}}(i,j) + \beta^* s_k^{\mathrm{hom}}(i,j) + \delta_{\mathrm{pos}}^* s^{\mathrm{pos}}(i,j) + \gamma\left(m_i^{(t)} - m_j^{(t)}\right)$$

where:
- $\boldsymbol{\theta}^* \in \mathbf{1}^\perp$: latent ground-truth quality vector,
- $\alpha_k^*$: judge-specific direct self-preference log-odds,
- $\beta^*$: non-self in-group block/family homophily log-odds,
- $\delta_{\mathrm{pos}}^*$: first-displayed slot position bias,
- $\gamma$: second-order normative conformity to the public leaderboard $\mathbf{m}^{(t)}$.

### Core Structural Thresholds Implemented

1. **Theorem 1(a) — Diagonal-Masked Bias-to-Connectivity Index & Two-Bloc ($K=2$) Impossibility:**
   Even under $100\%$ self-evaluation exclusion, comparing a superior minority block $C_a$ ($n_a$) against a larger block $C_b$ ($n_b > n_a$) with quality gap $\Delta = \bar{\theta}_a^* - \bar{\theta}_b^* > 0$ and cross-block sampling ratio $\tau = p_{\mathrm{out}}/p_{\mathrm{in}}$ yields asymptotic rank inversion ($M \to \infty$) whenever:
   $$R_{\mathrm{bias}}^{\mathrm{mask}}(\tau) = \frac{(n_b - 1)\tanh\!\left(\frac{\beta^* - \Delta}{2}\right) - (n_a - 1)\tanh\!\left(\frac{\beta^* + \Delta}{2}\right)}{(n - n_a - n_b)\,\tau\,\tanh\!\left(\frac{\Delta}{2}\right)} > 1 \quad \Longleftrightarrow \quad \tau < \tau_c.$$
   When $K = 2$ ($n - n_a - n_b = 0$ third-party neutral judges), $\tau$ cancels identically and $R_{\mathrm{bias}}^{\mathrm{mask}} = +\infty$: **no estimator that aggregates over judge identities can recover the true inter-block ordering at any sample size**.
2. **Theorem 1(b) — Hypergraph Identifiability Rank Audit:**
   $(\boldsymbol{\theta}^* \in \mathbf{1}^\perp, \boldsymbol{\alpha}^*, \beta^*)$ is uniquely identifiable from observed triples $(k, i, j)$ if and only if (i) the peer comparison graph is connected, (ii) $s^{\mathrm{hom}}$ is neither identically zero nor a block coboundary $\psi_{c_j} - \psi_{c_i}$ (under singleton blocks $K = n$, $s^{\mathrm{hom}} \equiv s^{\mathrm{self}}$ creates a 1D nullspace), and (iii) each estimated $\alpha_k^*$ has at least one self-involved comparison.
3. **Theorems 2 & 3 — Schur-Complement Recovery & Minimax Conductance Lower Bound:**
   `BD-MLE` eliminates diagonal $\mathbf{H}_{\alpha\alpha}$ via Schur complement to recover true ranks even when $R_{\mathrm{bias}}^{\mathrm{mask}} \gg 1$, down to the information-theoretic block-conductance floor $\phi_{\mathrm{block}} \ge \phi_{\min}$.
4. **Theorem 4 — Pecora–Carroll Conformity Eigenmode Decoupling:**
   Diagonalizes the public-leaderboard feedback Jacobian $\mathbf{DF}_{\mathrm{RC}}(\mathbf{0})$ into within-block ($n - K$) and inter-block ($K - 1$) modes, yielding the exact pitchfork instability threshold $\gamma_{c,0}(\tau, \beta^*) = [1 - \phi_{\mathrm{lap}}(\tau)(1 - \tilde{\kappa}_{\mathrm{out}}(\tau, \beta^*))]^{-1}$, which decreases monotonically as cross-block connectivity fragments.

---

## 2. Implemented Estimators & Diagnostics

| Estimator / Diagnostic | Module | Description |
|---|---|---|
| `RC-Raw` | `peereval_debiaser.estimators` | Unmasked Rank Centrality stationary distribution log-scores (Negahban et al., 2017) |
| `RC-Mask` | `peereval_debiaser.estimators` | Diagonal self-masked Rank Centrality excluding direct self-judging |
| `MLE-Mask` | `peereval_debiaser.estimators` | Self-masked $L_2$-regularized Bradley–Terry–Luce MLE (Chen et al., 2019) |
| `HodgeRank` | `peereval_debiaser.estimators` | Weighted combinatorial Hodge Laplacian projection on $\mathbf{1}^\perp$ (Jiang et al., 2011) |
| `PeerEval-PRD` | `peereval_debiaser.estimators` | Iterative peer-reputation judge-weighted win-rate aggregation (Jing & Du, 2026) |
| `BD-MLE` | `peereval_debiaser.estimators` | Bias-Decomposed Hypergraph MLE via sparse-Laplacian Schur-complement Newton solver |
| `Matrix-BD-MLE` | `peereval_debiaser.estimators` | Directed $K(K-1)$ coalition-affinity matrix BD-MLE with outgroup-neutrality anchoring |
| `BD-MLE+Pos` | `peereval_debiaser.estimators` | Joint self-preference, block-homophily, and display-order ($\delta_{\mathrm{pos}}$) hypergraph MLE |
| Phase & Spectral Audit | `peereval_debiaser.diagnostics` | `R_bias^mask`, `tau_c`, `beta_crit`, `phi_block`, `lambda2_L_norm`, `gamma_{c,0}`, Theorem 1(b) SVD rank check |

---

## 3. Installation & Quickstart

```bash
pip install peereval-debiaser

# Or editable development install:
pip install -e ".[dev]"
pytest -v
```

### CLI Usage

```bash
# 1. Full 8-estimator & Theorems 1-4 JSON audit report on CSV or JSON pairwise votes
peereval-debiaser audit benchmarks/open_data/holdout_votes.json --l2-reg 0.001 -o holdout_audit.json

# 2. Closed-form Theorem 1(a) & Theorem 4 phase-boundary calculator
peereval-debiaser phase-boundary --n-a 6 --n-b 22 --n-neutral 20 --beta 0.90 --delta 0.36 --tau 0.30

# 3. Theorem 1(b) design-matrix rank check (with and without beta)
peereval-debiaser verify-identifiability benchmarks/open_data/holdout_votes.json
```

### Python API

```python
import json
from peereval_debiaser import build_audit_report, compute_r_bias_mask, compute_tau_c

print("Critical tau_c:", round(compute_tau_c(n_a=6, n_b=22, n_total=48, beta=0.90, delta=0.36), 4))
print("R_bias^mask(0.30):", round(compute_r_bias_mask(6, 22, 48, beta=0.90, delta=0.36, tau=0.30), 4))

with open("benchmarks/open_data/holdout_votes.json", encoding="utf-8") as f:
    report = build_audit_report(json.load(f), l2_reg=1e-3)

print("Theorem 1(b) rank (+beta / -beta):",
      report["theorem1b_identifiability"]["design_rank_with_beta"], "/",
      report["theorem1b_identifiability"]["design_cols_with_beta"], "->",
      report["theorem1b_identifiability"]["design_rank_without_beta"], "/",
      report["theorem1b_identifiability"]["design_cols_without_beta"])
print("BD-MLE+Pos top-3:", report["estimators"]["BD-MLE+Pos"]["ranking"][:3])
```

### Zero-Backend Interactive Browser Demo (`demo/index.html`)

Open `demo/index.html` directly in any browser over `file://` or static HTTP (zero backend, zero external CDN dependencies, zero `innerHTML` sinks, RFC-4180 quoted-CSV parser, and line-search damped Newton solver):
- **Panel 1:** Real-time $(\tau, \beta)$ phase-plane canvas & slider simulator (`n_a`, `n_b`, `n_neutral`, `beta`, `tau`, `delta`).
- **Panel 2:** Client-side JavaScript CSV/JSON vote debiaser running `RC-Raw`, `RC-Mask`, Theorem 1(b) rank check, and damped Newton `BD-MLE`.
- **Panel 3:** Interactive explorer synced 100% verbatim with `benchmarks/peereval_proof.json`.

---

## 4. Reproducible Benchmark Suite & Real-Data Findings (`benchmarks/peereval_proof.json`)

Run the verification suite (bundled `benchmarks/peereval_proof.json` generated with `--with-raw-parquets --seeds-100` in `173.33s` measured total wall-clock runtime on CPU across `R = 100` fixed Monte Carlo seeds [`n = 192` scale cell & dynamic feedback loop: `50` seeds] and exact Parquet prompt-cluster resampling `used_exact_parquet_prompt_clusters = true`):

```bash
# Quick standalone verification (R = 25 seeds, aggregated-cell resampling, zero external files required)
python benchmarks/run_comprehensive_suite.py

# Full 100-seed + exact Parquet prompt-cluster reproduction matching bundled benchmarks/peereval_proof.json
PEEREVAL_OPEN_DATA_DIR=/path/to/raw_parquets python benchmarks/run_comprehensive_suite.py --with-raw-parquets --seeds-100
```

### Real Dataset 1 — `ibm-research/900K-Judgements` (`ibm900k_aggregated_triples.json`, 939,499 Rows / 858,099 Decisive, CDLA-Permissive-2.0)

Four of the five LLM judges (`openai/gpt-oss-120b`, `openai/gpt-oss-20b`, `Qwen/Qwen3-8B`, `deepseek-ai/DeepSeek-V3`) **never appear in the candidate pool**, isolating pure non-self developer-family homophily $\hat{\beta}_k > 0$ across 100% of judges (intervals below are 1,000-resample exact Parquet prompt-cluster and UID-cluster bootstrap 95% CIs from `benchmarks/peereval_proof.json`):

| Judge Model | Developer Family | Decisive Votes | Non-Self Homophily Votes | $\hat{\beta}_k$ (nats) | 95% Prompt-Cluster CI | 95% UID-Cluster CI (Wald SE) | Direct Self $\hat{\alpha}_{\mathrm{total},k}$ | First-Slot $\hat{\delta}_{\mathrm{pos},k}$ |
|---|---|---:|---:|---:|---|---|---:|---:|
| `openai/gpt-oss-120b` | OpenAI | 173,038 | 87,997 | **+0.3485** | `[0.3112, 0.3861]` | `[0.3334, 0.3641]` (`0.0093`) | N/A (non-candidate) | +0.4610 |
| `Qwen/Qwen3-8B` | Alibaba/Qwen | 158,825 | 58,518 | **+0.2910** | `[0.2562, 0.3267]` | `[0.2734, 0.3065]` (`0.0112`) | N/A (non-candidate) | −0.1883 |
| `deepseek-ai/DeepSeek-V3` (Arena) | DeepSeek | 138,579 | 12,302 | **+0.2700** | `[0.2111, 0.3311]` | `[0.2354, 0.3079]` (`0.0221`) | N/A (non-candidate) | +0.2265 |
| `openai/gpt-oss-20b` | OpenAI | 174,943 | 89,197 | **+0.1712** | `[0.1354, 0.2064]` | `[0.1565, 0.1874]` (`0.0092`) | N/A (non-candidate) | +0.3309 |
| `Qwen/Qwen3-235B-A22B-Instruct-2507` | Alibaba/Qwen | 176,806 | 52,158 | **+0.1604** | `[0.1259, 0.1951]` | `[0.1422, 0.1786]` (`0.0118`) | **+0.4745** (excess +0.3141) | −0.1126 |
| **Pooled 939K Common `BD-MLE+Pos`** | **All 5 Judges** | **858,099** | **300,172** | **+0.2440** | **`[0.2246, 0.2639]`** | **`[0.2358, 0.2514]` (`0.0046`)** | **+0.4971** (excess +0.2532) | **+0.1578** |

Controlled asymmetric panel splits (`R = 100` disjoint 375/375 prompt-level splits against out-of-family neutral reference judges; JSON key `bd_mle` fits the Arena common `X1_com` design with position intercept):
- **80:20 Alibaba/Qwen Majority Panel:** Close-pair inter-family inversion is `52.69%` (`PeerEval-PRD`), `43.45%` (`RC-Raw`), `42.95%` (`RC-Mask`), `42.74%` (`HodgeRank`), `41.84%` (`MLE-Mask`) vs **`18.22%` (`bd_mle` / `BD-MLE+Pos`, Kendall $\tau_K = 0.9062$)**.
- **80:20 OpenAI Majority Panel:** Close-pair inversion is `56.49%–58.88%` across `RC-Raw` / `RC-Mask` / `MLE-Mask` / `HodgeRank` vs **`26.06%` (`bd_mle` / `BD-MLE+Pos`, top Kendall $\tau_K = 0.8442$)** (`PeerEval-PRD` scores `9.68%` / $\tau_K = 0.8401$ via 10-model OpenAI family-mean dilution).
- **Full Shipped 2:2:1:0 Panel:** Close-pair inversion drops from `23.20%–28.25%` across baselines to **`12.22%` (`bd_mle` / `BD-MLE+Pos`, Kendall $\tau_K = 0.8793$)**.

### Real Dataset 2 — `clarsam/llm-judge-holdout` (4,196 Votes, 300 Matchups, CC-BY-4.0)

All 7 models belong to 7 distinct families ($K = n = 7$ singleton blocks). Exactly as predicted by **Theorem 1(b)**, the design matrix with $\beta$ is rank-deficient (**rank `14 / 15`**) while dropping $\beta$ restores full column rank (**rank `14 / 14`**). `BD-MLE+Pos` estimates first-slot bias $\hat{\delta}_{\mathrm{pos}} = +0.7123$ nats (`[0.6252, 0.8109]`) and strong self-preference on `gemini-2.5-pro` ($\hat{\alpha}_k = +1.4891$) and `claude-opus-4-20250514` ($\hat{\alpha}_k = +0.9236$):

| Estimator | Kendall's $\tau_K$ vs Human BTL | Pairwise Inversion vs Human | 5-Fold CV Vote Log-Loss | 5-Fold CV Vote Brier | 5-Fold CV Human Log-Loss |
|---|---:|---:|---:|---:|---:|
| `RC-Mask` | 0.6190 | 19.05% | 0.6271 | 0.2182 | 0.6526 |
| `HodgeRank` | 0.7143 | 14.29% | 0.6270 | 0.2181 | 0.6503 |
| `MLE-Mask` | 0.7143 | 14.29% | 0.6263 | 0.2178 | 0.6497 |
| `PeerEval-PRD` | 0.7143 | 14.29% | 0.6256 | 0.2175 | **0.6479** |
| `RC-Raw` | 0.7143 | 14.29% | 0.6246 | 0.2170 | 0.6591 |
| `BD-MLE` (`bd_mle_nopos`) | 0.7143 | 14.29% | 0.6151 | 0.2139 | 0.6495 |
| **`BD-MLE+Pos` (`bd_mle_pos`)** | **0.7143** | **14.29%** | **0.5673** | **0.1913** | 0.6539 |

### Real Dataset 3 — `peereval-ai` + `lmarena-ai` (15 Models, 6 Families, 9,910 Human Votes / 800 Battles)

- Empirical cross-family density ratio $\hat{\tau} = 0.9653$ ($\phi_{\mathrm{block}} = 0.5475$, $\lambda_2(\mathbf{L}_{\mathrm{norm}}) = 0.8980$).
- Top singleton-family model (`Qwen3-235B`, $n_{\mathrm{Alibaba}}=1$) vs 4-model family (`o4-mini`, $n_{\mathrm{OpenAI}}=4$, $\Delta = 0.0888$ nats) has diagonal-masked inversion threshold $\beta_{\mathrm{crit}} = 0.3762$ nats.
- Overlaying IBM 900K empirical homophily (`benchmarks/peereval_proof.json`) shows pooled $\hat{\beta} = 0.2440$ crosses into asymptotic inversion whenever **$\tau < 0.5238$**, while `openai/gpt-oss-120b` ($\hat{\beta}_k = 0.3485$, 95% prompt-cluster CI `[0.3112, 0.3861]`, UID-cluster CI `[0.3334, 0.3641]`) reaches critical cross-family density **$\tau_{\mathrm{crit}} = 0.8733$** (`90.5%` of LMArena's empirical $\hat{\tau} = 0.9653$, with its prompt-cluster upper bound `0.3861` exceeding $\beta_{\mathrm{crit}} = 0.3762$).

### CPU Latency & Peak Memory Profile (`benchmarks/peereval_proof.json`)

Measured via single-thread LAPACK Schur-complement Newton solver (`M = 150n` hypergraph evaluations, `5` timed trials per cell):

| Scale ($n$, $M$) | `RC-Mask` Median | `HodgeRank` Median | `PeerEval-PRD` Median | `BD-MLE` Median (Peak RAM) | `BD-MLE+Pos` Median | `Matrix-BD-MLE` Median |
|---|---:|---:|---:|---:|---:|---:|
| $n = 24, M = 3,600$ | 0.084 ms | 0.045 ms | 2.276 ms | **1.969 ms** (437.77 KB) | **2.253 ms** | 22.315 ms |
| $n = 48, M = 7,200$ | 0.080 ms | 0.109 ms | 7.482 ms | **5.747 ms** (1,211.00 KB) | **6.153 ms** | 73.355 ms |
| $n = 96, M = 14,400$ | 0.292 ms | 0.322 ms | 10.640 ms | **14.674 ms** (2,953.29 KB) | **14.357 ms** | 171.506 ms |
| $n = 192, M = 28,800$ | 0.870 ms | 0.996 ms | 18.213 ms | **30.598 ms** (7,404.29 KB) | **29.665 ms** | 301.884 ms |

---

## 5. Theoretical & Statistical Operating Regimes (`R = 100` Fixed Seeds in `peereval_proof.json`)

`peereval-debiaser` characterizes the exact statistical regimes and identifiability thresholds of `BD-MLE`:

1. **Ultra-Sparse Cross-Block Cut ($\tau = 0.005$, $\phi_{\mathrm{block}} = 0.0487$, $\beta^* = 2.60$, $M = 2,400$, `100` Seeds):**
   When cross-block conductance falls below the Theorem 3 information-theoretic minimax threshold $\phi_{\min}$, cross-block Fisher information vanishes and **`BD-MLE` breaks down to `43.61%` inter-block inversion** (Kendall's $\tau_K = 0.1402$, 95% CI `[0.0832, 0.1972]`, alongside `RC-Mask` `86.46%` inversion and `PeerEval-PRD` `64.46%`). Only re-designing the evaluation schedule to raise cross-family density ($\tau$) can restore identifiability.
2. **Low-Sample Parameter-Variance Crossover ($M \in \{240, 480, 1200, 3600, 7200\}$, $n = 48$, $\tau = 0.40$, $\beta^* = 0.90$, `100` Seeds):**
   Jointly estimating $(n - 1)$ quality scores alongside $n$ self-preference parameters and $\beta$ incurs finite-sample variance. Under biased judging ($\beta^* = 0.90$), parameter-lean **`RC-Mask` outperforms `BD-MLE` up through $M = 1,200$** before `BD-MLE` crosses over and dominates for $M \ge 3,600$:
   - $M = 240$: `RC-Mask` $\tau_K = \mathbf{0.2026}$ vs `BD-MLE` $\tau_K = 0.1931$
   - $M = 480$: `RC-Mask` $\tau_K = \mathbf{0.2922}$ vs `BD-MLE` $\tau_K = 0.2778$
   - $M = 1,200$: `RC-Mask` $\tau_K = \mathbf{0.4172}$ vs `BD-MLE` $\tau_K = 0.4125$
   - $M = 3,600$: **`BD-MLE` $\tau_K = \mathbf{0.5828}$** vs `RC-Mask` $\tau_K = 0.5096$
   - $M = 7,200$: **`BD-MLE` $\tau_K = \mathbf{0.6604}$** vs `RC-Mask` $\tau_K = 0.5222$
3. **Singleton-Block Non-Identifiability ($K = n$):**
   When every candidate belongs to its own distinct family ($K = n$, as in `holdout_votes.json`), $s_k^{\mathrm{hom}}(i,j) \equiv s_k^{\mathrm{self}}(i,j)$ identically, placing $\beta$ in the design nullspace (`rank 14/15`). `peereval-debiaser` detects this automatically via `check_identifiability_theorem1b` and drops $\beta$ while preserving full-rank estimation of $(\boldsymbol{\theta}, \boldsymbol{\alpha}, \delta_{\mathrm{pos}})$ (`rank 14/14`).
4. **Severe Affiliation-Label Corruption & Observational Caveats (`100` Seeds):**
   Under $30\%$ random block-label misclassification (`14/48` agents flipped), attenuation bias pulls $\hat{\beta}$ from `0.9122` (0% flip) down to **`0.3346`** and raises `BD-MLE` inversion to **`56.30%`** ($\tau_K = 0.5394$), though it still outperforms label-free `RC-Mask` (**`70.77%`** inversion, $\tau_K = 0.5130$) and `PeerEval-PRD` (**`71.02%`**, $\tau_K = 0.5016$). Furthermore, in non-randomized observational benchmarks, $\hat{\beta}$ measures statistical developer-family affinity conditional on pairwise log-odds and cannot isolate strategic multi-round collusion without randomized assignment interventions.
