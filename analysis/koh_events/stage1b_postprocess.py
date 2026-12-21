#!/usr/bin/env python3
"""
stage1b_postprocess.py — STAGE 1 postprocessing.

Reads the per-system tables written by stage1_transport.py and produces the
manuscript-ready aggregates:

    compact               block mean +/- SEM for every observable
    collapse budget       D_str ratio = D_0 ratio x f_eff ratio, with errors
    jump autocorrelation  C_k/C_0 vs lag, block mean +/- SEM
    Cesaro consistency    truncated series vs the direct f_eff estimator
    fit-window comparison the SI robustness table
    sub-diffusion         log-log MSD exponents per channel
    LaTeX fragments       generated tables, nothing typed by hand

All definitions and statistics come from definitions.py.

USAGE
    python stage1b_postprocess.py --indir results/tables/stage1_transport/canonical
    python stage1b_postprocess.py --indir ... --make-plots --write-tex
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import definitions as D                                     # noqa: E402

STAGE = "stage1b_postprocess"

VALUE_COLS = ["D_tot_A2_per_ps", "D_veh_A2_per_ps", "D_str_A2_per_ps",
              "D_cross_A2_per_ps", "D_closure_A2_per_ps",
              "Gamma_raw_per_OH_ps", "jump_msq_A2", "D0_A2_per_ps", "f_eff",
              "fit_R2_tot", "fit_R2_str", "exponent_tot", "exponent_veh",
              "exponent_str"]

RENAME = {"D_tot_A2_per_ps": "D_tot", "D_veh_A2_per_ps": "D_veh",
          "D_str_A2_per_ps": "D_str", "D_cross_A2_per_ps": "D_cross",
          "Gamma_raw_per_OH_ps": "Gamma_raw", "jump_msq_A2": "jsq",
          "D0_A2_per_ps": "D0"}


def read_stage1(indir: Path) -> Dict[str, pd.DataFrame]:
    """Read either a single variant directory or a tree of per-system folders."""
    out = {}
    for key in ["blocks", "msd", "jumpcorr", "diagnostics", "events"]:
        direct = indir / f"stage1_{key}.csv"
        if direct.exists():
            out[key] = pd.read_csv(direct)
            continue
        # Read only explicit physical-system directories.  A broad one-level
        # glob also matches ``postprocessed/stage1_diagnostics.csv`` and causes
        # the aggregate diagnostics table to ingest itself on every rerun.
        paths = [indir / system / f"stage1_{key}.csv"
                 for system in D.SYSTEM_ORDER]
        parts = [pd.read_csv(p) for p in paths if p.exists()]
        out[key] = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    if out["blocks"].empty:
        raise SystemExit(f"No stage1_blocks.csv found under {indir}\n"
                         f"Expected either {indir}/stage1_blocks.csv or "
                         f"{indir}/<system>/stage1_blocks.csv")
    found = sorted(out["blocks"]["system"].unique(),
                   key=lambda x: D.SYSTEM_ORDER.index(x) if x in D.SYSTEM_ORDER else 99)
    missing = [s for s in D.SYSTEM_ORDER if s not in found]
    print(f"  systems found  : {found}")
    if missing:
        print(f"  SYSTEMS MISSING: {missing}")
        print("  Concentration-series results (budget, ratios) will be incomplete.")
    return out


# =============================================================================
# aggregation
# =============================================================================

def aggregate(blocks: pd.DataFrame) -> pd.DataFrame:
    """Block mean +/- SEM per (system, fit_window). Two-stage reduction, D7."""
    rows = []
    for (system, window), g in blocks.groupby(["system", "fit_window"], sort=False):
        rec = {"system": system, "c_M": float(g["c_M"].iloc[0]),
               "n_OH": int(g["n_OH"].iloc[0]), "fit_window": window,
               "n_blocks": int(g["block"].nunique()),
               "n_transfers_total": int(g["n_transfers"].sum()),
               "n_fit_points": float(g["n_fit_points"].iloc[0])}
        for col in VALUE_COLS:
            if col not in g.columns:
                continue
            m, s, n = D.mean_sem_n(g[col].values)
            name = RENAME.get(col, col)
            rec[f"{name}_mean"], rec[f"{name}_sem"] = m, s
        rec["max_abs_closure"] = float(g["D_closure_A2_per_ps"].abs().max())
        den = rec["D_veh_mean"] + rec["D_str_mean"]
        rec["D_cross_cancellation_percent"] = (100.0 * rec["D_cross_mean"] / den
                                               if den else np.nan)
        rec["D_str_over_D_veh"] = (rec["D_str_mean"] / rec["D_veh_mean"]
                                   if rec["D_veh_mean"] else np.nan)
        rows.append(rec)
    return D.order_by_system(pd.DataFrame(rows))


def collapse_budget(agg: pd.DataFrame) -> pd.DataFrame:
    """
    Dilute/concentrated ratios with quadrature errors, plus the closure check
    D_str ratio == D_0 ratio x f_eff ratio. This is the paper's central equation.
    """
    out = []
    for window, g in agg.groupby("fit_window", sort=False):
        g = g.sort_values("c_M")
        if len(g) < 2:
            continue
        lo, hi = g.iloc[0], g.iloc[-1]
        rec = {"fit_window": window,
               "low_system": lo["system"], "low_c_M": float(lo["c_M"]),
               "high_system": hi["system"], "high_c_M": float(hi["c_M"])}
        ratios = {}
        for name in ["Gamma_raw", "jsq", "D0", "f_eff", "D_str", "D_tot", "D_veh"]:
            mc, sc = f"{name}_mean", f"{name}_sem"
            if mc not in g.columns:
                continue
            r, e = D.ratio_with_error(float(lo[mc]), float(lo.get(sc, np.nan)),
                                      float(hi[mc]), float(hi.get(sc, np.nan)))
            rec[f"{name}_low"], rec[f"{name}_high"] = float(lo[mc]), float(hi[mc])
            rec[f"{name}_ratio"], rec[f"{name}_ratio_sem"] = r, e
            ratios[name] = r
        if {"D_str", "D0", "f_eff"}.issubset(ratios):
            pred = ratios["D0"] * ratios["f_eff"]
            rec["budget_D0_x_feff"] = pred
            rec["budget_residual_percent"] = (100.0 * (ratios["D_str"] - pred)
                                              / ratios["D_str"])
        out.append(rec)
    return pd.DataFrame(out)


def jump_autocorrelation(ck: pd.DataFrame):
    """C_k/C_0 with block SEMs, the power-law envelope, and k_half."""
    if ck.empty:
        return pd.DataFrame(), pd.DataFrame()
    agg = (ck.groupby(["system", "c_M", "k"])
             .agg(Ck_mean=("Ck", "mean"),
                  Ck_over_C0_mean=("Ck_over_C0", "mean"),
                  Ck_over_C0_sem=("Ck_over_C0", D.sem),
                  n_blocks=("block", "nunique"),
                  n_pairs_total=("n_pairs", "sum")).reset_index())

    rows = []
    for (system, c_M), g in agg.groupby(["system", "c_M"], sort=False):
        g = g[g["k"] >= 1].sort_values("k")
        if g.empty:
            continue
        k = g["k"].values.astype(float)
        y = g["Ck_over_C0_mean"].values.astype(float)
        a = np.abs(y)
        # envelope power law |C_k|/C_0 ~ k^-alpha over k >= 5
        m = k >= 5
        alpha = r2 = np.nan
        if m.sum() >= 4:
            p = np.polyfit(np.log(k[m]), np.log(a[m]), 1)
            res = np.log(a[m]) - np.polyval(p, np.log(k[m]))
            ss = float(np.sum((np.log(a[m]) - np.log(a[m]).mean()) ** 2))
            alpha, r2 = float(-p[0]), (1 - float(np.sum(res ** 2)) / ss if ss else np.nan)
        # interpolated half-decay lag
        thr, kh = 0.5 * a[0], np.nan
        for i in range(1, len(a)):
            if a[i] <= thr:
                kh = i + (a[i - 1] - thr) / (a[i - 1] - a[i])
                break
        # Cesaro means of the alternating partial sums
        S = [1.0 + 2.0 * np.sum(y[:n]) for n in range(1, len(y) + 1)]
        ces = {f"cesaro_k{kk}": (S[kk - 2] + S[kk - 1]) / 2
               for kk in (10, 20, 30) if len(S) >= kk}
        rows.append({"system": system, "c_M": c_M, "kmax": int(k.max()),
                     "C1_over_C0": float(y[0]),
                     "abs_C1": float(a[0]), "abs_Cmax": float(a[-1]),
                     "alpha": alpha, "alpha_R2": r2, "k_half": kh,
                     "f_eff_series_truncated": float(S[-1]), **ces})
    return D.order_by_system(agg), D.order_by_system(pd.DataFrame(rows))


def cesaro_check(series: pd.DataFrame, agg: pd.DataFrame,
                 primary: str) -> pd.DataFrame:
    """
    Consistency of the two f_eff estimators.

    Presented as a consistency check, not a convergence proof: for alpha < 1 the
    tail beyond the truncation is not negligible, which is why D_str/D_0 is the
    primary estimator throughout.
    """
    if series.empty or agg.empty:
        return pd.DataFrame()
    direct = (agg[agg["fit_window"] == primary]
              .set_index("system")["f_eff_mean"].to_dict())
    rows = []
    for _, r in series.iterrows():
        d = direct.get(r["system"], np.nan)
        rec = {"system": r["system"], "c_M": r["c_M"], "f_eff_direct": d}
        devs = []
        for kk in (10, 20, 30):
            col = f"cesaro_k{kk}"
            if col in r and np.isfinite(r[col]) and np.isfinite(d) and d:
                rec[col] = float(r[col])
                devs.append(abs(100.0 * (r[col] - d) / d))
        rec["max_deviation_percent"] = max(devs) if devs else np.nan
        rows.append(rec)
    return D.order_by_system(pd.DataFrame(rows))


def fit_window_comparison(agg: pd.DataFrame) -> pd.DataFrame:
    cols = ["system", "c_M", "fit_window", "n_fit_points",
            "D_tot_mean", "D_tot_sem", "D_str_mean", "D_str_sem",
            "D_cross_mean", "f_eff_mean", "f_eff_sem",
            "fit_R2_tot_mean", "exponent_tot_mean"]
    return agg[[c for c in cols if c in agg.columns]].copy()


def subdiffusion_table(agg: pd.DataFrame, primary: str) -> pd.DataFrame:
    g = agg[agg["fit_window"] == primary] if primary in set(agg["fit_window"]) else agg
    cols = ["system", "c_M", "exponent_tot_mean", "exponent_veh_mean",
            "exponent_str_mean", "fit_R2_tot_mean"]
    out = g[[c for c in cols if c in g.columns]].copy()
    out["regime"] = np.where(out.get("exponent_tot_mean", 1.0) < 0.8,
                             "sub-diffusive: D is effective over the window",
                             "approximately diffusive")
    return out


# =============================================================================
# LaTeX fragments
# =============================================================================

def pm(m: float, s: float) -> str:
    """siunitx value with 1-2 significant figures in the uncertainty."""
    if not np.isfinite(m):
        return "--"
    if not np.isfinite(s) or s == 0:
        return f"\\num{{{m:.4g}}}"
    digits = max(0, int(-np.floor(np.log10(abs(s)))) + 1)
    unc = int(round(s * 10 ** digits))
    if unc == 0:
        unc, digits = 1, digits + 1
    return f"\\num{{{m:.{digits}f}({unc})}}"


def write_tex(outdir: Path, agg: pd.DataFrame, budget: pd.DataFrame,
              series: pd.DataFrame, primary: str) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    g = agg[agg["fit_window"] == primary].sort_values("c_M")

    L = ["% MAIN table -- generated by stage1b_postprocess.py, do not edit",
         "\\begin{table}[!htbp]", "\\centering",
         "\\caption{Factorisation of hydroxide structural diffusion, "
         "$D_{\\mathrm{str}}=\\tfrac16\\Gamma_{\\mathrm{raw}}"
         "\\langle|\\Delta\\mathbf r|^2\\rangle f_{\\mathrm{eff}}$. Block means "
         "with SEM over non-overlapping \\SI{1}{\\nano\\second} blocks.}",
         "\\label{tab:factorization}", "\\small",
         "\\begin{tabular}{rrrrrr}", "\\toprule",
         "$c$ / M & $\\Gamma_{\\mathrm{raw}}$ / ps$^{-1}$ & "
         "$\\langle|\\Delta\\mathbf r|^2\\rangle$ / \\AA$^2$ & "
         "$D_0$ / \\AA$^2$\\,ps$^{-1}$ & $D_{\\mathrm{str}}$ / \\AA$^2$\\,ps$^{-1}$ & "
         "$f_{\\mathrm{eff}}$ \\\\", "\\midrule"]
    for _, r in g.iterrows():
        L.append(" & ".join([f"{r['c_M']:.2f}",
                             pm(r["Gamma_raw_mean"], r["Gamma_raw_sem"]),
                             pm(r["jsq_mean"], r["jsq_sem"]),
                             pm(r["D0_mean"], r["D0_sem"]),
                             pm(r["D_str_mean"], r["D_str_sem"]),
                             pm(r["f_eff_mean"], r["f_eff_sem"])]) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    (outdir / "gen_stage1_factorization.tex").write_text("\n".join(L) + "\n")

    L = ["% SI -- decomposition",
         "\\begin{table}[!htbp]", "\\centering",
         "\\caption{Decomposition $D_{\\mathrm{tot}}=D_{\\mathrm{veh}}"
         "+D_{\\mathrm{str}}+D_{\\mathrm{cross}}$. All values in "
         "\\AA$^2$\\,ps$^{-1}$.}",
         "\\label{tab:si_decomposition}", "\\small",
         "\\begin{tabular}{rrrrrrr}", "\\toprule",
         "$c$ / M & $D_{\\mathrm{tot}}$ & $D_{\\mathrm{veh}}$ & "
         "$D_{\\mathrm{str}}$ & $D_{\\mathrm{cross}}$ & "
         "$D_{\\mathrm{str}}/D_{\\mathrm{veh}}$ & "
         "$100D_{\\mathrm{cross}}/(D_{\\mathrm{veh}}{+}D_{\\mathrm{str}})$ \\\\",
         "\\midrule"]
    for _, r in g.iterrows():
        L.append(" & ".join([f"{r['c_M']:.2f}",
                             pm(r["D_tot_mean"], r["D_tot_sem"]),
                             pm(r["D_veh_mean"], r["D_veh_sem"]),
                             pm(r["D_str_mean"], r["D_str_sem"]),
                             pm(r["D_cross_mean"], r["D_cross_sem"]),
                             f"\\num{{{r['D_str_over_D_veh']:.2f}}}",
                             f"\\num{{{r['D_cross_cancellation_percent']:.1f}}}"])
                 + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    (outdir / "gen_stage1_decomposition.tex").write_text("\n".join(L) + "\n")

    # inline macros so prose never contains a typed number
    if not budget.empty:
        b = budget[budget["fit_window"] == primary]
        b = b.iloc[0] if len(b) else budget.iloc[0]
        M = {"GammaRatio": f"{b.get('Gamma_raw_ratio', np.nan):.3f}",
             "JsqRatio": f"{b.get('jsq_ratio', np.nan):.4f}",
             "DzeroRatio": f"{b.get('D0_ratio', np.nan):.3f}",
             "DstrRatio": f"{b.get('D_str_ratio', np.nan):.2f}",
             "FeffRatio": f"{b.get('f_eff_ratio', np.nan):.2f}",
             "DtotRatio": f"{b.get('D_tot_ratio', np.nan):.2f}",
             "DtotRatioSem": f"{b.get('D_tot_ratio_sem', np.nan):.2f}",
             "BudgetResidual": f"{abs(b.get('budget_residual_percent', np.nan)):.2f}"}
        if not series.empty:
            s0 = series.sort_values("c_M")
            M.update({"AlphaLo": f"{s0['alpha'].iloc[0]:.2f}",
                      "AlphaHi": f"{s0['alpha'].iloc[-1]:.2f}",
                      "KhalfLo": f"{s0['k_half'].iloc[0]:.1f}",
                      "KhalfHi": f"{s0['k_half'].iloc[-1]:.1f}",
                      "KhalfRatio": f"{s0['k_half'].iloc[-1] / s0['k_half'].iloc[0]:.1f}"})
        (outdir / "gen_stage1_numbers.tex").write_text(
            "% generated inline macros, do not edit\n"
            + "\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in M.items()) + "\n")


# =============================================================================
# invariants
# =============================================================================

def build_invariants(agg, budget, cesaro, primary) -> D.InvariantSet:
    inv = D.InvariantSet(STAGE)

    def closure():
        if agg.empty:
            return False, "no data"
        m = float(agg["max_abs_closure"].abs().max())
        return m < 1e-9, f"max |closure| {m:.2e} A^2/ps (algebraic identity)"
    inv.add("closure_identity", "decomposition closes", closure, fatal=True)

    def budget_ok():
        if budget.empty or "budget_residual_percent" not in budget:
            return False, "not computed"
        b = budget[budget["fit_window"] == primary]
        if b.empty:
            return False, "primary window absent"
        r = float(b.iloc[0]["budget_residual_percent"])
        return abs(r) < 1.0, (f"D_str ratio {b.iloc[0]['D_str_ratio']:.2f} vs "
                              f"D0 x f_eff = {b.iloc[0]['budget_D0_x_feff']:.2f} "
                              f"({r:+.2f}%)")
    inv.add("budget_closes", "D_str ratio = D_0 ratio x f_eff ratio", budget_ok)

    def blocks_consistent():
        if agg.empty:
            return False, "no data"
        g = agg[agg["fit_window"] == primary]
        txt = ", ".join(f"{r['c_M']:g}M:{int(r['n_blocks'])}" for _, r in g.iterrows())
        return True, txt
    inv.add("block_counts", "blocks per system (partial discarded)", blocks_consistent)

    def cesaro_ok():
        if cesaro.empty or "max_deviation_percent" not in cesaro:
            return True, "not computed"
        m = float(cesaro["max_deviation_percent"].max())
        return m < 15.0, (f"max deviation of the Cesaro series from D_str/D_0 "
                          f"is {m:.1f}% (consistency check, not convergence)")
    inv.add("two_estimators_agree", "series and direct f_eff agree", cesaro_ok)

    def subdiff():
        g = agg[agg["fit_window"] == primary]
        if g.empty or "exponent_tot_mean" not in g:
            return True, "not computed"
        worst = float(g["exponent_tot_mean"].min())
        c = float(g.loc[g["exponent_tot_mean"].idxmin(), "c_M"])
        return worst > 0.8, (f"lowest MSD exponent {worst:.3f} at {c:g} M; below 0.8 "
                             f"the reported D is effective over the window only")
    inv.add("diffusive_regime", "sub-diffusion disclosure", subdiff)

    def complete_series():
        if agg.empty:
            return False, "no data"
        g = agg[agg["fit_window"] == primary]
        found = sorted(g["system"].unique(),
                       key=lambda x: D.SYSTEM_ORDER.index(x)
                       if x in D.SYSTEM_ORDER else 99)
        missing = [s for s in D.SYSTEM_ORDER if s not in found]
        if missing:
            return False, (f"only {len(found)}/6 systems present ({found}); "
                           f"missing {missing}. Check for clobbered per-system "
                           f"output.")
        return True, "all six systems present"
    inv.add("concentration_series_complete",
            "every concentration is present before ratios are formed",
            complete_series, fatal=True)
    return inv


# =============================================================================
# plots
# =============================================================================

def make_plots(figdir: Path, agg, ck_agg, series, primary) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"  plots skipped: {exc}")
        return
    figdir.mkdir(parents=True, exist_ok=True)
    g = agg[agg["fit_window"] == primary].sort_values("c_M")

    fig, ax = plt.subplots(figsize=(5.4, 3.8))
    for key in ["D_tot", "D_veh", "D_str", "D_cross"]:
        ax.errorbar(g["c_M"], g[f"{key}_mean"], yerr=np.abs(g[f"{key}_sem"]),
                    marker="o", capsize=2, label=key)
    ax.axhline(0, lw=0.7, color="0.5")
    ax.set_xlabel("c / M"); ax.set_ylabel(r"$\mathrm{\AA^2\,ps^{-1}}$")
    ax.legend(frameon=False); fig.tight_layout()
    fig.savefig(figdir / "stage1_decomposition.pdf"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.4, 3.8))
    ax.errorbar(g["c_M"], g["D0_mean"], yerr=np.abs(g["D0_sem"]), marker="s",
                capsize=2, label=r"$D_0$")
    ax.errorbar(g["c_M"], g["D_str_mean"], yerr=np.abs(g["D_str_sem"]), marker="o",
                capsize=2, label=r"$D_{\rm str}$")
    ax.set_yscale("log"); ax.set_xlabel("c / M")
    ax.set_ylabel(r"$\mathrm{\AA^2\,ps^{-1}}$"); ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(figdir / "stage1_budget.pdf"); plt.close(fig)

    if not ck_agg.empty:
        fig, ax = plt.subplots(figsize=(5.4, 3.8))
        for _sys, gg in ck_agg.groupby("system", sort=False):
            gg = gg[gg["k"] >= 1].sort_values("k")
            ax.plot(gg["k"], np.abs(gg["Ck_over_C0_mean"]), marker="o", ms=3,
                    label=f"{gg['c_M'].iloc[0]:g} M")
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlabel("jump lag k"); ax.set_ylabel(r"$|C_k/C_0|$")
        ax.legend(frameon=False, fontsize=7, ncol=2)
        fig.tight_layout(); fig.savefig(figdir / "stage1_memory_envelope.pdf")
        plt.close(fig)
    print(f"  figures -> {figdir}")


# =============================================================================
# main
# =============================================================================

def main() -> None:
    ap = argparse.ArgumentParser(
        description="Stage 1 postprocessing.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--indir", required=True, type=Path,
                    help="Stage 1 variant directory, e.g. .../stage1_transport/canonical")
    ap.add_argument("--outdir", type=Path, default=None)
    ap.add_argument("--figdir", type=Path, default=None)
    ap.add_argument("--texdir", type=Path, default=None)
    ap.add_argument("--primary-window", default=None,
                    help="Defaults to the canonical window (10:100) when present, "
                         "otherwise the numerically smallest.")
    ap.add_argument("--make-plots", action="store_true")
    ap.add_argument("--write-tex", action="store_true")
    args = ap.parse_args()

    indir = args.indir.resolve()
    outdir = (args.outdir or indir / "postprocessed").resolve()
    outdir.mkdir(parents=True, exist_ok=True)

    tables = read_stage1(indir)
    blocks = tables["blocks"]
    # Windows MUST be ordered numerically. Sorting the labels as strings puts
    # '100:500' before '10:100' and silently selects the wrong primary window.
    windows = D.sort_windows(blocks["fit_window"].unique())
    primary = D.choose_primary_window(windows, requested=args.primary_window)

    print("#" * 90)
    print(f"STAGE 1b — POSTPROCESSING   (definitions v{D.__version__})")
    print(f"  input   : {indir}")
    print(f"  output  : {outdir}")
    print(f"  windows : {windows}   primary: {primary}")
    print("#" * 90)

    agg = aggregate(blocks)
    budget = collapse_budget(agg)
    ck_agg, series = jump_autocorrelation(tables["jumpcorr"])
    ces = cesaro_check(series, agg, primary)
    fitcmp = fit_window_comparison(agg)
    subd = subdiffusion_table(agg, primary)

    for name, df in [("compact", agg), ("collapse_budget", budget),
                     ("jump_autocorrelation", ck_agg), ("memory_series", series),
                     ("cesaro_consistency", ces), ("fit_window_comparison", fitcmp),
                     ("subdiffusion", subd), ("diagnostics", tables["diagnostics"])]:
        if df is not None and not df.empty:
            df.to_csv(outdir / f"stage1_{name}.csv", index=False)
            print(f"  wrote stage1_{name}.csv  rows={len(df):,}")

    if args.write_tex:
        write_tex(args.texdir or outdir / "tex", agg, budget, series, primary)
        print(f"  LaTeX fragments -> {args.texdir or outdir / 'tex'}")
    if args.make_plots:
        make_plots(args.figdir or outdir / "figures", agg, ck_agg, series, primary)

    show = [c for c in ["system", "c_M", "n_blocks", "Gamma_raw_mean", "jsq_mean",
                        "D0_mean", "D_str_mean", "f_eff_mean", "D_tot_mean",
                        "D_cross_mean", "exponent_tot_mean"] if c in agg.columns]
    print("\nCOMPACT TABLE (primary window)")
    print(agg[agg["fit_window"] == primary][show].to_string(index=False))

    if not budget.empty:
        print("\nCOLLAPSE BUDGET")
        b = budget[budget["fit_window"] == primary]
        for _, r in b.iterrows():
            for n in ["Gamma_raw", "jsq", "D0", "f_eff", "D_str", "D_tot"]:
                k = f"{n}_ratio"
                if k in r and np.isfinite(r[k]):
                    e = r.get(f"{n}_ratio_sem", np.nan)
                    print(f"  {n:<10s} {r[k]:8.4f}" +
                          (f" +/- {e:.4f}" if np.isfinite(e) else ""))
            if np.isfinite(r.get("budget_residual_percent", np.nan)):
                print(f"  closure: D_str {r['D_str_ratio']:.2f} vs "
                      f"D0 x f_eff = {r['budget_D0_x_feff']:.2f} "
                      f"({r['budget_residual_percent']:+.2f}%)")

    if not series.empty:
        print("\nMEMORY DECAY")
        print(series[["system", "c_M", "C1_over_C0", "alpha", "alpha_R2",
                      "k_half"]].to_string(index=False))

    inv = build_invariants(agg, budget, ces, primary)
    inv.run(verbose=True)
    inv.to_frame().to_csv(outdir / "stage1_postprocess_invariants.csv", index=False)
    print(f"\nSTAGE 1b complete -> {outdir}")


if __name__ == "__main__":
    main()
