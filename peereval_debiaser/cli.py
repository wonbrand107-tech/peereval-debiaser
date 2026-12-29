"""Command-line interface for `peereval_debiaser`.

Usage examples:
  python -m peereval_debiaser audit votes.json --output audit_report.json
  python -m peereval_debiaser phase-boundary --n-a 6 --n-b 22 --n-neutral 20 --beta 0.90 --delta 0.36 --tau 0.30
  python -m peereval_debiaser verify-identifiability holdout_votes.json
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from typing import Any

from .diagnostics import (
    build_audit_report,
    check_identifiability_theorem1b,
    compute_beta_crit,
    compute_conformity_thresholds,
    compute_r_bias_mask,
    compute_tau_c,
)
from .estimators import parse_vote_records


def _load_input_file(path: str) -> Any:
    ext = os.path.splitext(path)[1].lower()
    if ext == ".csv":
        with open(path, encoding="utf-8-sig", newline="") as f:
            return list(csv.DictReader(f))
    if ext == ".jsonl":
        rows = []
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rows.append(json.loads(line))
        return rows
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _emit_json(obj: dict[str, Any], output_path: str | None, indent: int = 2) -> None:
    text = json.dumps(obj, indent=indent, ensure_ascii=False)
    if output_path:
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(text + "\n")
    else:
        sys.stdout.write(text + "\n")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="peereval-debiaser",
        description=(
            "Audit and debias endogenous peer-evaluation hypergraphs under self-preference, "
            "block homophily, and second-order conformity (DOI: 10.5281/zenodo.25691791)."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_audit = sub.add_parser("audit", help="Run all 8 estimators + Theorems 1-4 diagnostics and emit JSON audit report.")
    p_audit.add_argument("input", help="Path to CSV, JSON, or JSONL peer-evaluation vote file.")
    p_audit.add_argument("--family-map", help="Optional JSON file mapping model names to block/family names.")
    p_audit.add_argument("--delta-ref", type=float, default=0.25, help="Reference quality gap Delta > 0 (default: 0.25).")
    p_audit.add_argument("--l2-reg", type=float, default=1e-2, help="L2 ridge regularization strength (default: 1e-2).")
    p_audit.add_argument("--no-matrix-bd", action="store_true", help="Skip Matrix-BD-MLE directed coalition fit.")
    p_audit.add_argument("-o", "--output", help="Optional path to write JSON audit report (defaults to stdout).")

    p_phase = sub.add_parser("phase-boundary", help="Compute closed-form R_bias^mask, tau_c, beta_crit, and gamma_{c,0}.")
    p_phase.add_argument("--n-a", type=int, required=True, help="Minority block size n_a >= 1.")
    p_phase.add_argument("--n-b", type=int, required=True, help="Majority block size n_b > n_a.")
    p_phase.add_argument("--n-neutral", type=int, required=True, help="Third-party neutral judge count n - n_a - n_b >= 0.")
    p_phase.add_argument("--beta", type=float, required=True, help="In-group block homophily log-odds beta (nats).")
    p_phase.add_argument("--delta", type=float, default=0.36, help="True quality margin Delta > 0 (default: 0.36).")
    p_phase.add_argument("--tau", type=float, required=True, help="Cross-block comparison density ratio tau = p_out / p_in.")
    p_phase.add_argument("--p-in", type=float, default=0.75, help="Within-block baseline sampling probability p_in.")
    p_phase.add_argument("-o", "--output", help="Optional path to write JSON output.")

    p_id = sub.add_parser("verify-identifiability", help="Run Theorem 1(b) design-matrix rank check (with/without beta).")
    p_id.add_argument("input", help="Path to CSV, JSON, or JSONL peer-evaluation vote file.")
    p_id.add_argument("--family-map", help="Optional JSON file mapping model names to block/family names.")
    p_id.add_argument("-o", "--output", help="Optional path to write JSON output.")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "audit":
        payload = _load_input_file(args.input)
        fmap = _load_input_file(args.family_map) if args.family_map else None
        report = build_audit_report(
            payload,
            family_map=fmap,
            delta_ref=args.delta_ref,
            l2_reg=args.l2_reg,
            include_matrix_bd=not args.no_matrix_bd,
        )
        _emit_json(report, args.output)
        return 0

    if args.command == "phase-boundary":
        n_tot = args.n_a + args.n_b + args.n_neutral
        r_bias = compute_r_bias_mask(args.n_a, args.n_b, n_tot, args.beta, args.delta, args.tau)
        tau_c = compute_tau_c(args.n_a, args.n_b, n_tot, args.beta, args.delta)
        beta_crit = compute_beta_crit(args.n_a, args.n_b, n_tot, args.delta, args.tau)
        K_eff = 2 if args.n_neutral == 0 else 4
        m_eff = max(2, int(round(n_tot / float(K_eff))))
        conf = compute_conformity_thresholds(K=K_eff, m_b=m_eff, p_in=args.p_in, tau=args.tau, beta=args.beta)

        if math.isinf(r_bias) and r_bias > 0:
            regime = "K2_IMPOSSIBILITY"
        elif r_bias > 1.0:
            regime = "ASYMPTOTIC_INVERSION"
        else:
            regime = "TRUTH_RECOVERY"

        out = {
            "inputs": {
                "n_a": args.n_a,
                "n_b": args.n_b,
                "n_neutral": args.n_neutral,
                "n_total": n_tot,
                "beta": args.beta,
                "delta": args.delta,
                "tau": args.tau,
                "p_in": args.p_in,
            },
            "regime": regime,
            "R_bias_mask": "infinity" if math.isinf(r_bias) else round(r_bias, 6),
            "tau_c": "infinity" if math.isinf(tau_c) else round(tau_c, 6),
            "beta_crit": "infinity" if math.isinf(beta_crit) else round(beta_crit, 6),
            "conformity_thresholds": conf,
        }
        _emit_json(out, args.output)
        return 0

    if args.command == "verify-identifiability":
        payload = _load_input_file(args.input)
        fmap = _load_input_file(args.family_map) if args.family_map else None
        ds = parse_vote_records(payload, family_map=fmap)
        res = check_identifiability_theorem1b(
            ds.tr_i,
            ds.tr_j,
            ds.tr_k,
            c_candidates=ds.candidate_blocks,
            c_judges=ds.judge_blocks,
            judge_self_candidate=ds.judge_self_candidate,
            s_pos=ds.s_pos,
            include_pos=ds.has_position_info,
            active_alpha_only=not (len(ds.judges) == len(ds.candidates) and all(x >= 0 for x in ds.judge_self_candidate)),
        )
        _emit_json(res, args.output)
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
