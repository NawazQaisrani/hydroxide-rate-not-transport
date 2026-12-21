#!/usr/bin/env python3
"""Block-first postprocessor for the P2U representation-invariance test."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd

PROJECT = Path(os.environ.get("KOH_PROJECT_ROOT", ".")).resolve()  # folder holding the KOH results tree
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "koh_events"))
import definitions as D  # noqa: E402

VERSION = "0.1.0-candidate"
COMPONENTS = ("tot", "str", "veh", "cross")


def read_parts(indir: Path, name: str) -> pd.DataFrame:
    parts = []
    for system in D.SYSTEM_ORDER:
        p = indir / system / name
        if p.exists():
            parts.append(pd.read_csv(p, compression="infer"))
    if not parts:
        raise FileNotFoundError(f"No {name} under {indir}/<system>/")
    return pd.concat(parts, ignore_index=True)


def mean_sem(x: Sequence[float]) -> Tuple[float, float, int]:
    a = pd.to_numeric(pd.Series(x), errors="coerce").dropna().to_numpy(float)
    if len(a) == 0:
        return np.nan, np.nan, 0
    sem = float(np.std(a, ddof=1) / np.sqrt(len(a))) if len(a) > 1 else np.nan
    return float(np.mean(a)), sem, int(len(a))


def t90(df: int) -> float:
    try:
        from scipy.stats import t  # type: ignore
        return float(t.ppf(0.95, df))
    except Exception:
        return 1.645


def representation_summary(fits: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []
    for (system, c_M, window), g0 in fits.groupby(
        ["system", "c_M", "fit_window"], sort=False
    ):
        g0 = g0.sort_values("block")
        for component in COMPONENTS:
            full = g0[f"D_single_full_{component}_A2_per_ps"].to_numpy(float)
            boundary = g0[f"D_single_boundary_{component}_A2_per_ps"].to_numpy(float)
            pair = g0[f"D_pair_boundary_{component}_A2_per_ps"].to_numpy(float)
            mf, sf, nf = mean_sem(full)
            mb, sb, nb = mean_sem(boundary)
            mp, sp, npair = mean_sem(pair)
            d_full = pair - full
            d_exact = pair - boundary
            md, sd, nd = mean_sem(d_full)
            finite_exact = d_exact[np.isfinite(d_exact)]
            rows.append({
                "system": str(system), "c_M": float(c_M),
                "fit_window": str(window), "component": component,
                "n_blocks": int(min(nf, nb, npair)),
                "D_single_full_mean": mf, "D_single_full_sem": sf,
                "D_single_boundary_mean": mb, "D_single_boundary_sem": sb,
                "D_pair_boundary_mean": mp, "D_pair_boundary_sem": sp,
                "pair_minus_full_mean": md, "pair_minus_full_sem": sd,
                "pair_minus_full_relative": md / abs(mf) if abs(mf) > 1e-15 else np.nan,
                "max_abs_pair_minus_boundary_single": float(np.max(np.abs(finite_exact))) if len(finite_exact) else np.nan,
                "mean_abs_pair_minus_boundary_single": float(np.mean(np.abs(finite_exact))) if len(finite_exact) else np.nan,
            })
    out = pd.DataFrame(rows)
    so = {s: i for i, s in enumerate(D.SYSTEM_ORDER)}
    co = {c: i for i, c in enumerate(COMPONENTS)}
    out["_so"] = out["system"].map(so)
    out["_co"] = out["component"].map(co)
    return out.sort_values(["_so", "fit_window", "_co"]).drop(columns=["_so", "_co"]).reset_index(drop=True)


def equivalence_decisions(
    fits: pd.DataFrame,
    relative_margin: float,
    absolute_margin: float,
) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []
    for (system, c_M, window), g in fits.groupby(["system", "c_M", "fit_window"], sort=False):
        g = g.sort_values("block")
        for component in COMPONENTS:
            ref = g[f"D_single_full_{component}_A2_per_ps"].to_numpy(float)
            test = g[f"D_pair_boundary_{component}_A2_per_ps"].to_numpy(float)
            ok = np.isfinite(ref) & np.isfinite(test)
            ref, test = ref[ok], test[ok]
            diff = test - ref
            n = len(diff)
            mean_ref = float(np.mean(ref)) if n else np.nan
            mean_diff = float(np.mean(diff)) if n else np.nan
            sem = float(np.std(diff, ddof=1) / np.sqrt(n)) if n > 1 else np.nan
            crit = t90(n - 1) if n > 1 else np.nan
            lo = mean_diff - crit * sem if n > 1 else np.nan
            hi = mean_diff + crit * sem if n > 1 else np.nan
            margin = max(float(absolute_margin), float(relative_margin) * abs(mean_ref))
            if n < 2 or not np.isfinite(lo + hi):
                decision = "INSUFFICIENT"
            elif lo >= -margin and hi <= margin:
                decision = "EQUIVALENT"
            elif lo > margin or hi < -margin:
                decision = "DIFFERENT"
            else:
                decision = "INCONCLUSIVE"
            rows.append({
                "system": str(system), "c_M": float(c_M), "fit_window": str(window),
                "component": component, "n_paired_blocks": n,
                "single_full_mean": mean_ref, "pair_boundary_mean": float(np.mean(test)) if n else np.nan,
                "paired_difference_mean": mean_diff, "paired_difference_sem": sem,
                "paired_difference_90CI_low": lo, "paired_difference_90CI_high": hi,
                "equivalence_margin_A2_per_ps": margin,
                "relative_margin_fraction": relative_margin,
                "absolute_margin_A2_per_ps": absolute_margin,
                "decision": decision,
                "decision_scope": "pair-boundary sampling versus locked full-grid estimate",
            })
    return pd.DataFrame(rows)


def correlation_summary(corr: pd.DataFrame) -> pd.DataFrame:
    cols = [
        "T_k_A2", "S_k_A2", "V_k_A2", "H_sv_k_A2", "H_vs_k_A2",
        "D_tot_corr_K_A2_per_ps", "D_str_corr_K_A2_per_ps",
        "D_veh_corr_K_A2_per_ps", "D_cross_corr_K_A2_per_ps",
        "D_cross_local_A2_per_ps", "D_cross_memory_K_A2_per_ps",
    ]
    rows: List[Dict[str, object]] = []
    for (system, c_M, k), g in corr.groupby(["system", "c_M", "k"], sort=False):
        rec: Dict[str, object] = {
            "system": str(system), "c_M": float(c_M), "k": int(k),
            "n_blocks": int(g["block"].nunique()),
            "n_pairs_total": int(pd.to_numeric(g["n_pairs"], errors="coerce").fillna(0).sum()),
        }
        for col in cols:
            m, s, _ = mean_sem(g[col])
            rec[f"{col}_mean"] = m
            rec[f"{col}_sem"] = s
        rows.append(rec)
    out = pd.DataFrame(rows)
    so = {s: i for i, s in enumerate(D.SYSTEM_ORDER)}
    out["_so"] = out["system"].map(so)
    return out.sort_values(["_so", "k"]).drop(columns="_so").reset_index(drop=True)


def correlation_checkpoints(summary: pd.DataFrame, requested: Sequence[int]) -> pd.DataFrame:
    available = sorted(set(summary["k"].astype(int)))
    keep = sorted(set([k for k in requested if k in available] + [max(available)]))
    return summary[summary["k"].isin(keep)].reset_index(drop=True)


def boundary_sampling_summary(msd: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []
    for (system, c_M, target), g in msd.groupby(
        ["system", "c_M", "target_lag_ps"], sort=False
    ):
        w = pd.to_numeric(g["n_origins"], errors="coerce").to_numpy(float)
        actual = pd.to_numeric(g["mean_actual_lag_ps"], errors="coerce").to_numpy(float)
        error = pd.to_numeric(g["mean_lag_error_ps"], errors="coerce").to_numpy(float)
        abs_error = pd.to_numeric(g["mean_abs_lag_error_ps"], errors="coerce").to_numpy(float)
        ok = np.isfinite(w + actual + error + abs_error) & (w > 0)
        if not np.any(ok):
            continue
        w = w[ok]
        rec = {
            "system": str(system), "c_M": float(c_M),
            "target_lag_ps": float(target),
            "n_blocks": int(g["block"].nunique()),
            "n_origins_total": int(np.sum(w)),
            "weighted_mean_actual_lag_ps": float(np.average(actual[ok], weights=w)),
            "weighted_mean_lag_error_ps": float(np.average(error[ok], weights=w)),
            "weighted_mean_abs_lag_error_ps": float(np.average(abs_error[ok], weights=w)),
            "max_abs_lag_error_ps": float(np.nanmax(pd.to_numeric(g["max_abs_lag_error_ps"], errors="coerce"))),
        }
        rec["weighted_relative_abs_lag_error"] = (
            rec["weighted_mean_abs_lag_error_ps"] / float(target)
        )
        rows.append(rec)
    out = pd.DataFrame(rows)
    so = {s: i for i, s in enumerate(D.SYSTEM_ORDER)}
    out["_so"] = out["system"].map(so)
    return out.sort_values(["_so", "target_lag_ps"]).drop(columns="_so").reset_index(drop=True)


def wide_primary(summary: pd.DataFrame, primary: str) -> pd.DataFrame:
    x = summary[summary["fit_window"].astype(str) == primary].copy()
    cols = [
        "D_single_full_mean", "D_single_full_sem", "D_pair_boundary_mean",
        "D_pair_boundary_sem", "pair_minus_full_mean", "pair_minus_full_sem",
        "pair_minus_full_relative",
    ]
    wide = x.pivot(index=["system", "c_M"], columns="component", values=cols)
    wide.columns = [f"{value}_{component}" for value, component in wide.columns]
    wide = wide.reset_index()
    return D.order_by_system(wide)


def write_read_first(
    path: Path,
    primary: str,
    summary: pd.DataFrame,
    wide: pd.DataFrame,
    decisions: pd.DataFrame,
    checkpoints: pd.DataFrame,
    sampling: pd.DataFrame,
    kmax: int,
) -> None:
    pdec = decisions[decisions["fit_window"].astype(str) == primary]
    counts = pdec["decision"].value_counts().to_dict()
    exact = summary[summary["fit_window"].astype(str) == primary][[
        "system", "component", "max_abs_pair_minus_boundary_single"
    ]]
    # Only compact k=0,30,kmax cross-term rows belong in READ_FIRST.
    ck = checkpoints[checkpoints["k"].isin(sorted(set([0, 30, kmax])))]
    ck = ck[[
        "system", "c_M", "k", "D_cross_corr_K_A2_per_ps_mean",
        "D_cross_local_A2_per_ps_mean", "D_cross_memory_K_A2_per_ps_mean",
        "n_pairs_total",
    ]]
    sample = sampling[sampling["target_lag_ps"].isin([10.0, 50.0, 100.0, 200.0, 500.0])][[
        "system", "target_lag_ps", "weighted_mean_actual_lag_ps",
        "weighted_mean_abs_lag_error_ps", "n_origins_total",
    ]]
    lines = [
        "P2U PAIR-VERSUS-SINGLE DIFFUSION TEST — READ FIRST",
        "=" * 62,
        "",
        "Question: can Dtot, Dstr, Dveh, and Dcross be expressed entirely with",
        "exact transfer-pair rewards without changing the physical transport?",
        "",
        "THE THREE TESTS MUST NOT BE MIXED",
        "1. single_boundary vs pair_boundary: exact same coordinates and samples.",
        "   This is the strict representation test and must agree numerically.",
        "2. single_full vs pair_boundary: locked full-grid sampling vs irregular",
        "   pair-boundary sampling. Use paired block uncertainty/equivalence results.",
        "3. finite-k reward sums: mechanistic memory diagnostic only; k truncation",
        "   is not evidence that the representations differ.",
        "",
        f"PRIMARY WINDOW: {primary} ps",
        "",
        "STRICT BOUNDARY IDENTITY (maximum blockwise diffusion difference)",
        exact.to_string(index=False),
        "",
        "FULL-GRID VERSUS PAIR-BOUNDARY PRIMARY RESULTS",
        wide.to_string(index=False),
        "",
        "CANDIDATE EQUIVALENCE DECISIONS",
        f"Counts: {counts}",
        pdec[[
            "system", "component", "paired_difference_mean",
            "paired_difference_90CI_low", "paired_difference_90CI_high",
            "equivalence_margin_A2_per_ps", "decision",
        ]].to_string(index=False),
        "",
        "PAIR-CORRELATION CROSS-TERM CHECKPOINTS",
        ck.to_string(index=False),
        "",
        "PAIR-BOUNDARY PHYSICAL-TIME SAMPLING",
        sample.to_string(index=False),
        "",
        "Interpretation rule:",
        "- Exact boundary closure establishes that one pair representation can carry",
        "  all four terms without changing the underlying hydroxide trajectory.",
        "- Statistical agreement with the full grid determines whether pair boundaries",
        "  are also a sufficiently dense time sampling for each reported coefficient.",
        "- The direct time-domain coefficients remain primary. Correlation sums explain",
        "  local versus delayed memory and should be read together with their k tail.",
        "",
        "The equivalence margin is a predeclared candidate analysis choice, not a",
        "validator requirement. Review it before locking a publication claim.",
    ]
    path.write_text("\n".join(lines) + "\n")
def main() -> None:
    ap = argparse.ArgumentParser(description="Postprocess P2U representation test.")
    ap.add_argument(
        "--indir", type=Path,
        default=PROJECT / "results" / "pipeline2" / "P2_representation_invariance" / "canonical",
    )
    ap.add_argument("--outdir", type=Path, default=None)
    ap.add_argument("--relative-margin", type=float, default=0.10)
    ap.add_argument("--absolute-margin", type=float, default=0.002)
    ap.add_argument("--checkpoints", default="0,1,5,10,30,60,100,200")
    args = ap.parse_args()
    if args.relative_margin <= 0 or args.absolute_margin <= 0:
        raise SystemExit("equivalence margins must be positive")

    indir = args.indir.resolve()
    outdir = (args.outdir or indir / "postprocessed").resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    fits = read_parts(indir, "P2U_diffusion_blocks.csv")
    corr = read_parts(indir, "P2U_pair_correlations_blocks.csv.gz")
    msd = read_parts(indir, "P2U_boundary_msd_blocks.csv")

    summary = representation_summary(fits)
    decisions = equivalence_decisions(fits, args.relative_margin, args.absolute_margin)
    cs = correlation_summary(corr)
    requested = [int(x) for x in args.checkpoints.split(",") if x.strip()]
    cp = correlation_checkpoints(cs, requested)
    sampling = boundary_sampling_summary(msd)
    primary = f"{D.FIT_WINDOW[0]:g}:{D.FIT_WINDOW[1]:g}"
    wide = wide_primary(summary, primary)

    summary.to_csv(outdir / "P2U_representation_summary.csv", index=False)
    decisions.to_csv(outdir / "P2U_equivalence_decisions.csv", index=False)
    cs.to_csv(outdir / "P2U_pair_correlation_summary.csv.gz", index=False, compression="gzip")
    cp.to_csv(outdir / "P2U_correlation_checkpoints.csv", index=False)
    sampling.to_csv(outdir / "P2U_boundary_sampling_summary.csv", index=False)
    wide.to_csv(outdir / "P2U_primary_concentration_table.csv", index=False)
    config = {
        "version": VERSION, "primary_fit_window": primary,
        "relative_equivalence_margin": args.relative_margin,
        "absolute_equivalence_margin_A2_per_ps": args.absolute_margin,
        "confidence_interval": "two-sided 90% paired-block Student-t",
        "hard_validator_uses_equivalence_decision": False,
        "correlation_checkpoints": requested,
    }
    (outdir / "P2U_postprocess_config.json").write_text(
        json.dumps(config, indent=2, sort_keys=True) + "\n"
    )
    write_read_first(
        outdir / "P2U_READ_FIRST.txt", primary, summary, wide, decisions, cp, sampling,
        int(cs["k"].max())
    )
    print((outdir / "P2U_READ_FIRST.txt").read_text())


if __name__ == "__main__":
    main()
