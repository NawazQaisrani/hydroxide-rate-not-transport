#!/usr/bin/env python3
"""Postprocess P2 pair-level diffusion factorization.

Produces block-first concentration summaries, the exact endpoint multiplicative
suppression budget, and the fate-resolved nearest-neighbour pair-memory budget.
No publication figures are generated here.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

PROJECT = Path(os.environ.get("KOH_PROJECT_ROOT", ".")).resolve()  # folder holding the KOH results tree
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "koh_events"))
import definitions as D  # noqa: E402

VERSION = "1.0.0"
FATES = ["onward", "branch_back", "exact_return"]


def read_parts(indir: Path, filename: str) -> pd.DataFrame:
    parts = []
    for s in D.SYSTEM_ORDER:
        p = indir / s / filename
        if p.exists():
            parts.append(pd.read_csv(p))
    if not parts:
        raise FileNotFoundError(f"No {filename} under {indir}/<system>/")
    return pd.concat(parts, ignore_index=True)


def mean_sem(x) -> tuple[float, float, int]:
    a = pd.to_numeric(pd.Series(x), errors="coerce").dropna().to_numpy(float)
    if len(a) == 0:
        return np.nan, np.nan, 0
    mean = float(np.mean(a))
    sem = float(np.std(a, ddof=1) / np.sqrt(len(a))) if len(a) > 1 else np.nan
    return mean, sem, int(len(a))


def summarize_factorization(b: pd.DataFrame) -> pd.DataFrame:
    cols = [
        "Gamma_pair_per_OH_ps", "G0_pair_A2", "D0_pair_A2_per_ps",
        "Gamma_raw_per_OH_ps", "jump_msq_raw_A2", "D0_raw_A2_per_ps",
        "D_str_A2_per_ps", "f_raw", "eta_intra", "eta_inter",
        "DeltaD_total_A2_per_ps", "DeltaD_intra_A2_per_ps", "DeltaD_inter_A2_per_ps",
        "intra_loss_fraction", "inter_loss_fraction",
        "mean_pair_residence_ps_sameblock", "inv_mean_pair_residence_per_ps",
        "mean_n_raw_sameblock", "Gamma_raw_over_mean_nraw",
    ]
    rows = []
    for (system, c_M), g in b.groupby(["system", "c_M"], sort=False):
        rec = {
            "system": str(system), "c_M": float(c_M),
            "n_blocks": int(g["block"].nunique()),
            "n_pair_renewals_total": int(g["n_pair_renewals"].sum()),
        }
        for c in cols:
            m, s, n = mean_sem(g[c])
            rec[f"{c}_mean"] = m
            rec[f"{c}_sem"] = s

        # Ratio-of-means factors give an exact system-level identity while the
        # blockwise factor means/SEMs above retain the uncertainty estimate.
        D0r = rec["D0_raw_A2_per_ps_mean"]
        D0p = rec["D0_pair_A2_per_ps_mean"]
        Ds = rec["D_str_A2_per_ps_mean"]
        rec["eta_intra_ratio_of_means"] = D0p / D0r
        rec["eta_inter_ratio_of_means"] = Ds / D0p
        rec["f_raw_ratio_of_means"] = Ds / D0r
        rec["factor_product_ratio_of_means"] = (
            rec["eta_intra_ratio_of_means"] * rec["eta_inter_ratio_of_means"]
        )
        rec["factor_product_closure"] = (
            rec["factor_product_ratio_of_means"] - rec["f_raw_ratio_of_means"]
        )

        total = D0r - Ds
        intra = D0r - D0p
        inter = D0p - Ds
        rec["DeltaD_total_from_means"] = total
        rec["DeltaD_intra_from_means"] = intra
        rec["DeltaD_inter_from_means"] = inter
        rec["loss_budget_closure_from_means"] = intra + inter - total
        rec["intra_loss_fraction_from_means"] = intra / total if abs(total) > 1e-15 else np.nan
        rec["inter_loss_fraction_from_means"] = inter / total if abs(total) > 1e-15 else np.nan
        tau = rec["mean_pair_residence_ps_sameblock_mean"]
        nraw = rec["mean_n_raw_sameblock_mean"]
        gp = rec["Gamma_pair_per_OH_ps_mean"]
        gr = rec["Gamma_raw_per_OH_ps_mean"]
        rec["Gamma_pair_times_mean_tau"] = gp * tau if np.isfinite(tau) else np.nan
        rec["Gamma_pair_over_GammaRawDivNraw"] = (
            gp / (gr / nraw) if np.isfinite(nraw) and nraw > 0 and gr > 0 else np.nan
        )
        rows.append(rec)
    return D.order_by_system(pd.DataFrame(rows))


def summarize_correlations(c: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (system, c_M, k), g in c.groupby(["system", "c_M", "k"], sort=False):
        rec = {"system": str(system), "c_M": float(c_M), "k": int(k)}
        for col in ["Gk_A2", "G0_A2", "Gk_over_G0", "two_Gk_over_G0", "partial_factor", "cesaro_factor"]:
            m, s, _ = mean_sem(g[col])
            rec[f"{col}_mean"] = m
            rec[f"{col}_sem"] = s
        rec["n_pairs_total"] = int(g["n_pairs"].sum())
        rec["n_blocks"] = int(g["block"].nunique())
        rows.append(rec)
    return D.order_by_system(pd.DataFrame(rows))


def summarize_fates(f: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (system, c_M, fate), g in f.groupby(["system", "c_M", "fate"], sort=False):
        rec = {"system": str(system), "c_M": float(c_M), "fate": str(fate)}
        for col in [
            "P_fate", "mean_dot_A2", "mean_cos", "G1_contribution_A2",
            "G1_contribution_over_G0", "G1_triple_A2", "G1_triple_over_G0",
        ]:
            m, s, _ = mean_sem(g[col])
            rec[f"{col}_mean"] = m
            rec[f"{col}_sem"] = s
        rec["n_fate_total"] = int(g["n_fate"].sum())
        rec["n_triples_total"] = int(g.groupby("block")["n_triples_block"].first().sum())
        rec["n_blocks"] = int(g["block"].nunique())
        rows.append(rec)
    out = pd.DataFrame(rows)
    order = {f: i for i, f in enumerate(FATES)}
    out["_fo"] = out["fate"].map(order)
    sysorder = {s: i for i, s in enumerate(D.SYSTEM_ORDER)}
    out["_so"] = out["system"].map(sysorder)
    out = out.sort_values(["_so", "_fo"]).drop(columns=["_so", "_fo"])
    return out.reset_index(drop=True)


def endpoint_suppression(summary: pd.DataFrame) -> pd.DataFrame:
    x = summary.sort_values("c_M").reset_index(drop=True)
    lo, hi = x.iloc[0], x.iloc[-1]

    D0r_lo, D0r_hi = float(lo.D0_raw_A2_per_ps_mean), float(hi.D0_raw_A2_per_ps_mean)
    Ds_lo, Ds_hi = float(lo.D_str_A2_per_ps_mean), float(hi.D_str_A2_per_ps_mean)
    ei_lo, ei_hi = float(lo.eta_intra_ratio_of_means), float(hi.eta_intra_ratio_of_means)
    ee_lo, ee_hi = float(lo.eta_inter_ratio_of_means), float(hi.eta_inter_ratio_of_means)

    vals = [
        ("raw kinetic scale D0_raw", D0r_lo, D0r_hi),
        ("intra-pair factor eta_intra", ei_lo, ei_hi),
        ("inter-pair factor eta_inter", ee_lo, ee_hi),
        ("structural diffusion D_str", Ds_lo, Ds_hi),
    ]
    total_log = math.log(Ds_lo / Ds_hi)
    rows = []
    for label, a, b in vals:
        log_supp = math.log(a / b)
        rows.append({
            "component": label,
            "low_c_M": float(lo.c_M),
            "high_c_M": float(hi.c_M),
            "low_value": a,
            "high_value": b,
            "low_over_high": a / b,
            "log_suppression": log_supp,
            "fraction_of_total_log_suppression": (
                log_supp / total_log if label != "structural diffusion D_str" else 1.0
            ),
        })
    return pd.DataFrame(rows)


def fate_endpoint_budget(fate: pd.DataFrame) -> pd.DataFrame:
    concs = sorted(fate["c_M"].unique())
    lo, hi = concs[0], concs[-1]
    a = fate[fate["c_M"] == lo].set_index("fate")
    b = fate[fate["c_M"] == hi].set_index("fate")
    rows = []
    total_delta = 0.0
    temp = []
    for ft in FATES:
        x = float(a.loc[ft, "G1_contribution_over_G0_mean"])
        y = float(b.loc[ft, "G1_contribution_over_G0_mean"])
        d = y - x
        temp.append((ft, x, y, d))
        total_delta += d
    for ft, x, y, d in temp:
        rows.append({
            "fate": ft,
            "low_c_M": lo,
            "high_c_M": hi,
            "low_G1_contribution_over_G0": x,
            "high_G1_contribution_over_G0": y,
            "high_minus_low": d,
            "fraction_of_total_G1_change": d / total_delta if abs(total_delta) > 1e-15 else np.nan,
        })
    rows.append({
        "fate": "TOTAL",
        "low_c_M": lo,
        "high_c_M": hi,
        "low_G1_contribution_over_G0": sum(t[1] for t in temp),
        "high_G1_contribution_over_G0": sum(t[2] for t in temp),
        "high_minus_low": total_delta,
        "fraction_of_total_G1_change": 1.0,
    })
    return pd.DataFrame(rows)


def g1_cohort_comparison(corr: pd.DataFrame, fate: pd.DataFrame) -> pd.DataFrame:
    full = corr[corr["k"].astype(int) == 1][[
        "system", "c_M", "Gk_over_G0_mean", "Gk_over_G0_sem"
    ]].rename(columns={
        "Gk_over_G0_mean": "G1_full_over_G0_mean",
        "Gk_over_G0_sem": "G1_full_over_G0_sem",
    })
    tri = (
        fate.groupby(["system", "c_M"], as_index=False)["G1_triple_over_G0_mean"]
        .first()
        .rename(columns={"G1_triple_over_G0_mean": "G1_triple_over_G0_mean"})
    )
    x = full.merge(tri, on=["system", "c_M"], how="inner")
    x["triple_minus_full"] = x["G1_triple_over_G0_mean"] - x["G1_full_over_G0_mean"]
    x["triple_over_full"] = np.where(
        np.abs(x["G1_full_over_G0_mean"]) > 1e-15,
        x["G1_triple_over_G0_mean"] / x["G1_full_over_G0_mean"],
        np.nan,
    )
    return D.order_by_system(x)


def pair_memory_consistency(summary: pd.DataFrame, corr: pd.DataFrame) -> pd.DataFrame:
    kmax = int(corr["k"].max())
    tail = corr[corr["k"].astype(int) == kmax][[
        "system", "c_M", "partial_factor_mean", "partial_factor_sem",
        "cesaro_factor_mean", "cesaro_factor_sem"
    ]].copy()
    direct = summary[[
        "system", "c_M", "eta_inter_ratio_of_means", "eta_inter_mean", "eta_inter_sem"
    ]].copy()
    x = direct.merge(tail, on=["system", "c_M"], how="inner")
    x["kmax"] = kmax
    x["cesaro_minus_direct"] = x["cesaro_factor_mean"] - x["eta_inter_ratio_of_means"]
    return D.order_by_system(x)


def write_read_first(path: Path, s: pd.DataFrame, corr: pd.DataFrame, fate: pd.DataFrame,
                     endpoint: pd.DataFrame, fate_ep: pd.DataFrame,
                     cohort: pd.DataFrame, memory: pd.DataFrame) -> None:
    core_cols = [
        "c_M", "Gamma_pair_per_OH_ps_mean", "G0_pair_A2_mean",
        "D0_raw_A2_per_ps_mean", "D0_pair_A2_per_ps_mean", "D_str_A2_per_ps_mean",
        "eta_intra_ratio_of_means", "eta_inter_ratio_of_means", "f_raw_ratio_of_means",
        "intra_loss_fraction_from_means", "inter_loss_fraction_from_means",
        "mean_n_raw_sameblock_mean", "mean_pair_residence_ps_sameblock_mean",
        "Gamma_pair_times_mean_tau", "Gamma_pair_over_GammaRawDivNraw",
    ]
    k1 = corr[corr["k"].astype(int) == 1][[
        "system", "c_M", "Gk_over_G0_mean", "Gk_over_G0_sem"
    ]].copy()
    fdisp = fate[[
        "system", "c_M", "fate", "P_fate_mean", "mean_dot_A2_mean",
        "mean_cos_mean", "G1_contribution_over_G0_mean"
    ]].copy()

    lines = [
        "PAPER 2 / P2 PAIR DIFFUSION — READ FIRST",
        "=========================================",
        "",
        "PRIMARY EXACT FACTORIZATION",
        "---------------------------",
        "D_str = D0_raw * eta_intra * eta_inter",
        "eta_intra = D0_pair / D0_raw",
        "eta_inter = D_str / D0_pair",
        "therefore f_raw = eta_intra * eta_inter.",
        "",
        "Interpretation:",
        "  eta_intra : pair-scale renormalization after grouping raw jumps into exact pair rewards;",
        "  eta_inter : residual long-time correlation factor among successive pair rewards.",
        "",
        "CONCENTRATION SUMMARY",
        "---------------------",
        s[core_cols].to_string(index=False),
        "",
        "PAIR-RATE CONSISTENCY WITH FIGURES 1-2",
        "--------------------------------------",
        "Gamma_pair * <tau_pair> and Gamma_pair / (Gamma_raw/<N_raw>) should be near unity",
        "up to finite-window/censoring conventions.",
        "",
        "NEAREST-NEIGHBOUR PAIR-REWARD MEMORY",
        "------------------------------------",
        k1.to_string(index=False),
        "",
        "FATE-RESOLVED G1 BUDGET",
        "-----------------------",
        fdisp.to_string(index=False),
        "",
        "ENDPOINT MULTIPLICATIVE SUPPRESSION BUDGET",
        "------------------------------------------",
        endpoint.to_string(index=False),
        "",
        "FULL G1 VERSUS STAGE7C TRIPLE-COHORT G1",
        "---------------------------------------",
        cohort.to_string(index=False),
        "",
        "FINITE-k MEMORY CONSISTENCY DIAGNOSTIC",
        "--------------------------------------",
        memory.to_string(index=False),
        "",
        "ENDPOINT CHANGE OF FATE-RESOLVED NEAREST-NEIGHBOUR MEMORY",
        "----------------------------------------------------------",
        fate_ep.to_string(index=False),
        "",
        "IMPORTANT: Stage7 Figures 4-5 use the outgoing renewal vector q_m, whereas",
        "this P2 factorization uses the exact net pair-boundary reward g_m. They answer",
        "related but non-identical questions and must not be conflated.",
        "",
        "DO NOT interpret finite-k correlation sums as the primary eta_inter.",
        "The direct eta_inter = D_str/D0_pair is the primary transport quantity.",
        "Review and lock the numerical result before generating publication figures.",
    ]
    path.write_text("\n".join(lines) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description="Postprocess P2 pair diffusion.")
    ap.add_argument(
        "--indir", type=Path,
        default=PROJECT / "results" / "pipeline2" / "P2_pair_diffusion" / "canonical",
    )
    ap.add_argument("--outdir", type=Path, default=None)
    args = ap.parse_args()

    indir = args.indir.resolve()
    outdir = (args.outdir or indir / "postprocessed").resolve()
    outdir.mkdir(parents=True, exist_ok=True)

    b = read_parts(indir, "P2_factorization_blocks.csv")
    c = read_parts(indir, "P2_pair_correlations_blocks.csv")
    f = read_parts(indir, "P2_fate_memory_blocks.csv")
    d = read_parts(indir, "P2_diagnostics.csv")

    summary = summarize_factorization(b)
    corr = summarize_correlations(c)
    fate = summarize_fates(f)
    endpoint = endpoint_suppression(summary)
    fate_ep = fate_endpoint_budget(fate)
    cohort = g1_cohort_comparison(corr, fate)
    memory = pair_memory_consistency(summary, corr)

    summary.to_csv(outdir / "P2_factorization_summary.csv", index=False)
    corr.to_csv(outdir / "P2_pair_correlations.csv", index=False)
    fate.to_csv(outdir / "P2_fate_memory_summary.csv", index=False)
    endpoint.to_csv(outdir / "P2_endpoint_suppression_budget.csv", index=False)
    fate_ep.to_csv(outdir / "P2_fate_endpoint_G1_budget.csv", index=False)
    cohort.to_csv(outdir / "P2_G1_cohort_comparison.csv", index=False)
    memory.to_csv(outdir / "P2_pair_memory_consistency.csv", index=False)

    write_read_first(
        outdir / "P2_READ_FIRST.txt", summary, corr, fate, endpoint, fate_ep, cohort, memory
    )

    print((outdir / "P2_READ_FIRST.txt").read_text())


if __name__ == "__main__":
    main()
