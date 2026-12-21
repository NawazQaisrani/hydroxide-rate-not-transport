#!/usr/bin/env python3
"""
stage7d_postprocess.py
======================

Aggregate the three Stage 7c analyses across complete 1 ns blocks.

Primary outputs
---------------
A. stage7c_episode_length_distribution.csv
   stage7c_length_summary.csv

B. stage7c_pair_survival.csv
   stage7c_pair_hazard.csv

C. stage7c_pair_transition_fates.csv
   stage7c_transition_conditionals.csv

Cross-analysis output
---------------------
stage7c_three_analysis_summary.csv
stage7c_endpoint_changes.csv
stage7c_validation.json
STAGE7C_READ_FIRST.txt

Optional figures
----------------
stage7c_episode_length_distribution.pdf
stage7c_pair_survival.pdf
stage7c_pair_hazard.pdf
stage7c_pair_transition_fates.pdf
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "koh_events"))
import definitions as D  # noqa: E402

VERSION = "1.0.0"


def read_parts(indir: Path, filename: str) -> pd.DataFrame:
    parts = []
    for system in D.SYSTEM_ORDER:
        p = indir / system / filename
        if p.exists():
            parts.append(pd.read_csv(p))
    if not parts:
        raise FileNotFoundError(f"No {filename} found under {indir}/<system>/")
    return pd.concat(parts, ignore_index=True)


def aggregate_length(blocks: pd.DataFrame) -> pd.DataFrame:
    out = D.across_blocks(
        blocks,
        ["system", "c_M", "n_raw", "parity"],
        ["count", "probability", "n_episodes_block"],
    )
    return D.order_by_system(out)


def aggregate_length_summary(blocks: pd.DataFrame) -> pd.DataFrame:
    cols = [
        "n_pair_episodes", "mean_n_raw", "median_n_raw", "p90_n_raw",
        "max_n_raw", "P_odd", "P_even", "P_n1", "P_n_ge5", "P_n_ge10",
    ]
    out = D.across_blocks(blocks, ["system", "c_M"], cols)
    return D.order_by_system(out)


def aggregate_survival(blocks: pd.DataFrame) -> pd.DataFrame:
    out = D.across_blocks(
        blocks, ["system", "c_M", "time_ps"],
        ["survival", "n_at_risk", "n_episodes_block"],
    )
    return D.order_by_system(out)


def aggregate_hazard(blocks: pd.DataFrame) -> pd.DataFrame:
    out = D.across_blocks(
        blocks,
        ["system", "c_M", "t_start_ps", "t_end_ps", "t_mid_ps", "dt_ps"],
        ["hazard_per_ps", "n_at_risk", "n_exits"],
    )
    return D.order_by_system(out)


def aggregate_transition_blocks(blocks: pd.DataFrame) -> pd.DataFrame:
    cols = [
        "n_transition_triples",
        "P_onward", "P_branch_back", "P_exact_return",
        "P_exit_entry_vertex_total",
        "n_onward", "n_branch_back", "n_exact_return",
        "probability_closure",
    ]
    out = D.across_blocks(blocks, ["system", "c_M"], cols)
    return D.order_by_system(out)


def aggregate_transition_conditionals(blocks: pd.DataFrame) -> pd.DataFrame:
    """
    `n_rows_block` may be zero for a rare class.  D.across_blocks correctly
    ignores NaN conditional means but retains block counts for non-empty class
    records.
    """
    cols = ["n_events", "mean_current_n_raw", "mean_current_residence_ps", "P_current_odd"]
    out = D.across_blocks(blocks, ["system", "c_M", "fate"], cols)
    return D.order_by_system(out)


def nearest_survival(surv: pd.DataFrame, target: float) -> pd.DataFrame:
    rows = []
    for (system, c_M), g in surv.groupby(["system", "c_M"], sort=False):
        j = int(np.argmin(np.abs(g["time_ps"].to_numpy(dtype=float) - target)))
        r = g.iloc[j]
        rows.append({
            "system": system,
            "c_M": float(c_M),
            f"S_pair_{target:g}ps": float(r["survival_mean"]),
            f"S_pair_{target:g}ps_sem": float(r["survival_sem"]),
            f"S_pair_{target:g}ps_grid": float(r["time_ps"]),
        })
    return D.order_by_system(pd.DataFrame(rows))


def summary_table(length: pd.DataFrame, surv: pd.DataFrame, trans: pd.DataFrame) -> pd.DataFrame:
    cols = [
        "system", "c_M",
        "mean_n_raw_mean", "mean_n_raw_sem",
        "p90_n_raw_mean", "p90_n_raw_sem",
        "P_odd_mean", "P_odd_sem",
        "P_n1_mean", "P_n1_sem",
        "P_n_ge5_mean", "P_n_ge5_sem",
        "P_n_ge10_mean", "P_n_ge10_sem",
    ]
    base = length[[c for c in cols if c in length.columns]].copy()

    for t in [1.0, 2.0, 5.0, 10.0]:
        base = base.merge(nearest_survival(surv, t), on=["system", "c_M"], how="left")

    tcols = [
        "system", "c_M",
        "P_onward_mean", "P_onward_sem",
        "P_branch_back_mean", "P_branch_back_sem",
        "P_exact_return_mean", "P_exact_return_sem",
        "P_exit_entry_vertex_total_mean", "P_exit_entry_vertex_total_sem",
        "n_transition_triples_mean", "n_transition_triples_sem",
    ]
    base = base.merge(
        trans[[c for c in tcols if c in trans.columns]],
        on=["system", "c_M"], how="left"
    )
    return D.order_by_system(base)


def endpoint_changes(s: pd.DataFrame) -> pd.DataFrame:
    x = s.sort_values("c_M")
    lo, hi = x.iloc[0], x.iloc[-1]
    specs = [
        ("mean_n_raw_mean", "mean raw exchanges per pair episode"),
        ("P_odd_mean", "odd pair-episode probability"),
        ("S_pair_1ps", "pair survival at 1 ps"),
        ("S_pair_2ps", "pair survival at 2 ps"),
        ("S_pair_5ps", "pair survival at 5 ps"),
        ("P_onward_mean", "clock-free onward pair transition"),
        ("P_branch_back_mean", "branch-back pair transition"),
        ("P_exact_return_mean", "exact previous-edge return"),
    ]
    rows = []
    for col, label in specs:
        if col not in s.columns:
            continue
        a, b = float(lo[col]), float(hi[col])
        rows.append({
            "observable": label,
            "low_c_M": float(lo["c_M"]),
            "high_c_M": float(hi["c_M"]),
            "low_value": a,
            "high_value": b,
            "high_minus_low": b - a,
            "high_over_low": b / a if a != 0 else np.nan,
            "percent_change": 100.0 * (b - a) / abs(a) if a != 0 else np.nan,
        })
    return pd.DataFrame(rows)


def validate_all(diag: pd.DataFrame, summary: pd.DataFrame) -> Dict[str, object]:
    result = {"status": "PASS", "systems": [], "checks": {}}
    result["systems"] = list(diag["system"].astype(str)) if "system" in diag else []

    if "status" not in diag or not np.all(diag["status"].astype(str) == "PASS"):
        result["status"] = "FAIL"
        result["checks"]["per_system_stage7c"] = "FAIL"
    else:
        result["checks"]["per_system_stage7c"] = "PASS"

    if len(summary) != len(D.SYSTEM_ORDER):
        result["status"] = "FAIL"
        result["checks"]["six_system_summary"] = "FAIL"
    else:
        result["checks"]["six_system_summary"] = "PASS"

    if {"P_onward_mean", "P_branch_back_mean", "P_exact_return_mean"}.issubset(summary.columns):
        close = (
            summary["P_onward_mean"] +
            summary["P_branch_back_mean"] +
            summary["P_exact_return_mean"]
        )
        ok = bool(np.all(np.abs(close - 1.0) < 1e-10))
        result["checks"]["transition_probability_closure"] = "PASS" if ok else "FAIL"
        if not ok:
            result["status"] = "FAIL"

    if {"P_odd_mean", "P_even_mean"}.issubset(summary.columns):
        ok = bool(np.all(np.abs(summary["P_odd_mean"] + summary["P_even_mean"] - 1.0) < 1e-10))
        result["checks"]["parity_probability_closure"] = "PASS" if ok else "FAIL"
        if not ok:
            result["status"] = "FAIL"

    return result


def write_read_first(path: Path, summary: pd.DataFrame, endpoints: pd.DataFrame,
                     validation: Dict[str, object]) -> None:
    cols = [
        c for c in [
            "c_M",
            "mean_n_raw_mean",
            "P_odd_mean",
            "S_pair_1ps", "S_pair_2ps", "S_pair_5ps",
            "P_onward_mean", "P_branch_back_mean", "P_exact_return_mean",
        ] if c in summary.columns
    ]

    lines = [
        "STAGE 7c — READ FIRST",
        "======================",
        "",
        f"Validation: {validation['status']}",
        "",
        "A. PAIR-EPISODE LENGTH DISTRIBUTION",
        "-----------------------------------",
        "Use the full P(N_raw=n) table/figure to decide whether concentration shifts",
        "the entire distribution or primarily builds a long rattling tail.",
        "",
        "Parity identity:",
        "  P_odd = P(exit through episode-entry destination side)",
        "  P_even = P(exit through episode-entry origin side)",
        "This is an exact consequence of two-site alternation, not an independent",
        "finite-time propagation observable.",
        "",
        "B. PAIR SURVIVAL",
        "----------------",
        "S_pair(t)=P(tau_pair>=t) is empirical and block-resolved.",
        "The reported hazard is an interval conditional escape rate; no exponential",
        "or Markov assumption is imposed.",
        "",
        "C. CLOCK-FREE PAIR-TRANSITION FATE",
        "-----------------------------------",
        "For e_prev -> e_current -> e_next:",
        "  onward       = exit current edge through the vertex opposite entry;",
        "  branch_back  = exit through the entry vertex onto a different edge;",
        "  exact_return = e_next == e_prev.",
        "",
        "CONCENTRATION SUMMARY",
        "---------------------",
        summary[cols].to_string(index=False),
        "",
        "ENDPOINT CHANGES",
        "----------------",
        endpoints.to_string(index=False),
        "",
        "Interpret these three analyses together before extending the state model.",
    ]
    path.write_text("\n".join(lines) + "\n")


def make_plots(figdir: Path, dist: pd.DataFrame, surv: pd.DataFrame,
               haz: pd.DataFrame, trans: pd.DataFrame) -> None:
    import matplotlib.pyplot as plt

    figdir.mkdir(parents=True, exist_ok=True)

    # A. Exact episode-length distribution
    fig, ax = plt.subplots(figsize=(7.2, 5.0))
    for (system, c_M), g in dist.groupby(["system", "c_M"], sort=False):
        g = g.sort_values("n_raw")
        # Plot only probabilities that are nonzero at the block-mean level.
        h = g[g["probability_mean"] > 0]
        ax.plot(h["n_raw"], h["probability_mean"], marker="o", markersize=3,
                label=f"{c_M:g} M")
    ax.set_yscale("log")
    ax.set_xlabel(r"raw exchanges in pair episode, $N_{\rm raw}$")
    ax.set_ylabel(r"$P(N_{\rm raw}=n)$")
    ax.legend(frameon=False, ncol=2)
    fig.tight_layout()
    fig.savefig(figdir / "stage7c_episode_length_distribution.pdf")
    fig.savefig(figdir / "stage7c_episode_length_distribution.png", dpi=220)
    plt.close(fig)

    # B1. Survival
    fig, ax = plt.subplots(figsize=(7.2, 5.0))
    for (system, c_M), g in surv.groupby(["system", "c_M"], sort=False):
        g = g.sort_values("time_ps")
        h = g[g["survival_mean"] > 0.002]
        ax.plot(h["time_ps"], h["survival_mean"], label=f"{c_M:g} M")
    ax.set_xlim(left=0)
    ax.set_xlabel(r"$t$ / ps")
    ax.set_ylabel(r"$S_{\rm pair}(t)$")
    ax.legend(frameon=False, ncol=2)
    fig.tight_layout()
    fig.savefig(figdir / "stage7c_pair_survival.pdf")
    fig.savefig(figdir / "stage7c_pair_survival.png", dpi=220)
    plt.close(fig)

    # B2. Hazard.  Suppress bins whose mean at-risk count is <20.
    fig, ax = plt.subplots(figsize=(7.2, 5.0))
    for (system, c_M), g in haz.groupby(["system", "c_M"], sort=False):
        h = g[
            (g["n_at_risk_mean"] >= 20) &
            np.isfinite(g["hazard_per_ps_mean"])
        ].sort_values("t_mid_ps")
        ax.plot(h["t_mid_ps"], h["hazard_per_ps_mean"], label=f"{c_M:g} M")
    ax.set_xlim(left=0)
    ax.set_xlabel(r"$t$ / ps")
    ax.set_ylabel(r"conditional escape hazard / ps$^{-1}$")
    ax.legend(frameon=False, ncol=2)
    fig.tight_layout()
    fig.savefig(figdir / "stage7c_pair_hazard.pdf")
    fig.savefig(figdir / "stage7c_pair_hazard.png", dpi=220)
    plt.close(fig)

    # C. Pair-transition fate
    fig, ax = plt.subplots(figsize=(7.2, 5.0))
    x = trans["c_M"].to_numpy(dtype=float)
    for col, label in [
        ("P_onward_mean", "onward"),
        ("P_branch_back_mean", "branch-back"),
        ("P_exact_return_mean", "exact return"),
    ]:
        sem = col.replace("_mean", "_sem")
        ax.errorbar(x, trans[col], yerr=trans.get(sem), marker="o", capsize=2,
                    label=label)
    ax.set_xscale("log")
    ax.set_xlabel("KOH concentration / M")
    ax.set_ylabel("pair-transition probability")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(figdir / "stage7c_pair_transition_fates.pdf")
    fig.savefig(figdir / "stage7c_pair_transition_fates.png", dpi=220)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Stage 7d: aggregate pair-length, survival/hazard and pair-transition fate.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("--indir", type=Path, required=True,
                    help="Stage 7c per-system directory")
    ap.add_argument("--outdir", type=Path, default=None)
    ap.add_argument("--figdir", type=Path, default=None)
    ap.add_argument("--make-plots", action="store_true")
    args = ap.parse_args()

    indir = args.indir.resolve()
    outdir = (args.outdir or indir / "postprocessed").resolve()
    outdir.mkdir(parents=True, exist_ok=True)

    length_blocks = read_parts(indir, "stage7c_length_blocks.csv")
    length_summary_blocks = read_parts(indir, "stage7c_length_summary_blocks.csv")
    survival_blocks = read_parts(indir, "stage7c_survival_blocks.csv")
    hazard_blocks = read_parts(indir, "stage7c_hazard_blocks.csv")
    transition_blocks = read_parts(indir, "stage7c_transition_blocks.csv")
    transition_cond_blocks = read_parts(indir, "stage7c_transition_conditionals.csv")
    diag = read_parts(indir, "stage7c_diagnostics.csv")

    dist = aggregate_length(length_blocks)
    length = aggregate_length_summary(length_summary_blocks)
    surv = aggregate_survival(survival_blocks)
    haz = aggregate_hazard(hazard_blocks)
    trans = aggregate_transition_blocks(transition_blocks)
    trans_cond = aggregate_transition_conditionals(transition_cond_blocks)

    summary = summary_table(length, surv, trans)
    endpoints = endpoint_changes(summary)
    validation = validate_all(diag, summary)

    dist.to_csv(outdir / "stage7c_episode_length_distribution.csv", index=False)
    length.to_csv(outdir / "stage7c_length_summary.csv", index=False)
    surv.to_csv(outdir / "stage7c_pair_survival.csv", index=False)
    haz.to_csv(outdir / "stage7c_pair_hazard.csv", index=False)
    trans.to_csv(outdir / "stage7c_pair_transition_fates.csv", index=False)
    trans_cond.to_csv(outdir / "stage7c_transition_conditionals.csv", index=False)
    summary.to_csv(outdir / "stage7c_three_analysis_summary.csv", index=False)
    endpoints.to_csv(outdir / "stage7c_endpoint_changes.csv", index=False)
    diag.to_csv(outdir / "stage7c_diagnostics.csv", index=False)

    with open(outdir / "stage7c_validation.json", "w") as fh:
        json.dump(validation, fh, indent=2)

    write_read_first(
        outdir / "STAGE7C_READ_FIRST.txt", summary, endpoints, validation
    )

    if validation["status"] != "PASS":
        raise SystemExit(
            "Stage 7c validation failed; inspect stage7c_validation.json."
        )

    if args.make_plots:
        make_plots(args.figdir or outdir / "figures", dist, surv, haz, trans)

    print("#" * 96)
    print("STAGE 7c/d — THREE-ANALYSIS SUMMARY")
    print("#" * 96)
    show = [
        c for c in [
            "system", "c_M",
            "mean_n_raw_mean", "P_odd_mean",
            "S_pair_1ps", "S_pair_2ps", "S_pair_5ps",
            "P_onward_mean", "P_branch_back_mean", "P_exact_return_mean",
        ] if c in summary.columns
    ]
    print(summary[show].to_string(index=False))
    print("\nEndpoint changes")
    print(endpoints.to_string(index=False))
    print(f"\nValidation: {validation['status']}")
    print(f"Output    : {outdir}")


if __name__ == "__main__":
    main()
