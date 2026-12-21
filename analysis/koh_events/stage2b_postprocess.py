#!/usr/bin/env python3
"""
stage2b_postprocess.py — STAGE 2 postprocessing.

The question this stage answers: how much of the rate/correlation split is
convention, and what survives every event definition?

Outputs
    compact                block mean +/- SEM per (system, tau_core)
    partition_vs_tau       Gamma / jsq / D_0 / f_eff / D_str ratios vs tau_core
    invariance             the quantity that does NOT move: the D_str ratio
    tau0_validation        zero coring against the Stage 1 reference
    sampling               jumps per fit window, flagging undersampled tau
    memory_vs_tau          C_1/C_0 and the Cesaro estimator vs tau_core
    LaTeX fragments        the robustness table for the manuscript

USAGE
    python stage2b_postprocess.py --indir results/tables/stage2_coring/canonical \
        --stage1 results/tables/stage1_transport/canonical --make-plots --write-tex
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import definitions as D                                     # noqa: E402

STAGE = "stage2b_postprocess"

VALUES = ["Gamma_core_per_OH_ps", "jump_msq_A2", "D0_A2_per_ps",
          "D_str_A2_per_ps", "f_eff", "fit_R2", "mean_residence_fs"]
RENAME = {"Gamma_core_per_OH_ps": "Gamma", "jump_msq_A2": "jsq",
          "D0_A2_per_ps": "D0", "D_str_A2_per_ps": "D_str"}


def read_stage2(indir: Path) -> Dict[str, pd.DataFrame]:
    out = {}
    for key in ["blocks", "jumpcorr", "diagnostics"]:
        direct = indir / f"stage2_{key}.csv"
        if direct.exists():
            out[key] = pd.read_csv(direct)
            continue
        # Read only explicit physical-system directories. A broad one-level
        # glob also matches postprocessed/stage2_diagnostics.csv and makes the
        # aggregate diagnostics table ingest itself on repeated runs.
        paths = [indir / system / f"stage2_{key}.csv"
                 for system in D.SYSTEM_ORDER]
        parts = [pd.read_csv(p) for p in paths if p.exists()]
        out[key] = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    if out["blocks"].empty:
        raise SystemExit(f"No stage2_blocks.csv under {indir}")
    found = [s for s in D.SYSTEM_ORDER if s in set(out["blocks"]["system"])]
    missing = [s for s in D.SYSTEM_ORDER if s not in found]
    print(f"  systems found  : {found}")
    if missing:
        print(f"  SYSTEMS MISSING: {missing}")
    return out


def aggregate(blocks: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (system, tau, win), g in blocks.groupby(
            ["system", "tau_core_fs", "fit_window"], sort=False):
        rec = {"system": system, "c_M": float(g["c_M"].iloc[0]),
               "tau_core_fs": float(tau), "fit_window": win,
               "n_blocks": int(g["block"].nunique()),
               "n_events_total": int(g["n_events"].sum())}
        for col in VALUES:
            if col in g.columns:
                m, s, _ = D.mean_sem_n(g[col].values)
                name = RENAME.get(col, col)
                rec[f"{name}_mean"], rec[f"{name}_sem"] = m, s
        rows.append(rec)
    out = pd.DataFrame(rows)
    return out.sort_values(["c_M", "tau_core_fs"]).reset_index(drop=True)


def partition_vs_tau(agg: pd.DataFrame, primary: str) -> pd.DataFrame:
    """
    Dilute/concentrated ratios at each tau_core.

    This is the paper's robustness argument in one table: Gamma and f_eff ratios
    migrate strongly with the event definition while the D_str ratio does not.
    """
    g = agg[agg["fit_window"] == primary]
    rows = []
    for tau, gg in g.groupby("tau_core_fs"):
        gg = gg.sort_values("c_M")
        if len(gg) < 2:
            continue
        lo, hi = gg.iloc[0], gg.iloc[-1]
        rec = {"tau_core_fs": float(tau),
               "low_c_M": float(lo["c_M"]), "high_c_M": float(hi["c_M"])}
        for name in ["Gamma", "jsq", "D0", "f_eff", "D_str"]:
            mc, sc = f"{name}_mean", f"{name}_sem"
            if mc not in gg.columns:
                continue
            r, e = D.ratio_with_error(float(lo[mc]), float(lo.get(sc, np.nan)),
                                      float(hi[mc]), float(hi.get(sc, np.nan)))
            rec[f"{name}_low"], rec[f"{name}_high"] = float(lo[mc]), float(hi[mc])
            rec[f"{name}_ratio"], rec[f"{name}_ratio_sem"] = r, e
        if all(k in rec for k in ["D0_ratio", "f_eff_ratio", "D_str_ratio"]):
            pred = rec["D0_ratio"] * rec["f_eff_ratio"]
            rec["budget_D0_x_feff"] = pred
            rec["budget_residual_percent"] = (100.0 * (rec["D_str_ratio"] - pred)
                                              / rec["D_str_ratio"])
        rows.append(rec)
    if not rows:
        print("  NOTE: partition_vs_tau needs at least two concentrations; "
              "skipped.")
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values("tau_core_fs")


def sampling_table(agg: pd.DataFrame, prm_fit_max: float, primary: str) -> pd.DataFrame:
    g = agg[agg["fit_window"] == primary].copy()
    g["jumps_per_fit_window"] = g["Gamma_mean"] * prm_fit_max
    g["adequately_sampled"] = g["jumps_per_fit_window"] >= 10
    return g[["system", "c_M", "tau_core_fs", "Gamma_mean",
              "jumps_per_fit_window", "adequately_sampled",
              "D_str_mean", "f_eff_mean"]]


def tau0_validation(agg: pd.DataFrame, primary: str,
                    stage1_dir: Optional[Path]) -> pd.DataFrame:
    z = agg[(agg["fit_window"] == primary) & np.isclose(agg["tau_core_fs"], 0.0)]
    if z.empty:
        return pd.DataFrame()
    ref = None
    if stage1_dir is not None:
        p = stage1_dir / "postprocessed" / "stage1_compact.csv"
        if p.exists():
            s1 = pd.read_csv(p)
            s1 = s1[s1["fit_window"] == primary] if "fit_window" in s1 else s1
            ref = {}
            for _, r in s1.iterrows():
                c = round(float(r["c_M"]), 2)
                ref[("Gamma", c)] = float(r.get("Gamma_raw_mean", np.nan))
                ref[("jsq", c)] = float(r.get("jsq_mean", np.nan))
                ref[("D_str", c)] = float(r.get("D_str_mean", np.nan))
                ref[("f_eff", c)] = float(r.get("f_eff_mean", np.nan))
    rows = []
    for _, r in z.iterrows():
        c = round(float(r["c_M"]), 2)
        for q, refkey in [("Gamma", "Gamma_raw"), ("jsq", "jsq"),
                          ("D_str", "D_str"), ("f_eff", "f_eff")]:
            got = float(r.get(f"{q}_mean", np.nan))
            exp = (ref.get((q, c)) if ref is not None
                   else D.REFERENCE.get(refkey, {}).get(c))
            if exp is None or not np.isfinite(exp) or exp == 0:
                continue
            dev = 100.0 * (got - exp) / exp
            rows.append({"system": r["system"], "c_M": c, "quantity": q,
                         "cored_tau0": got, "stage1": exp,
                         "deviation_percent": dev,
                         "status": "OK" if abs(dev) <= 1.0 else "MISMATCH"})
    return pd.DataFrame(rows)


def memory_vs_tau(ck: pd.DataFrame) -> pd.DataFrame:
    if ck.empty:
        return pd.DataFrame()
    agg = (ck.groupby(["system", "c_M", "tau_core_fs", "k"])
             .agg(Ck_over_C0_mean=("Ck_over_C0", "mean"),
                  Ck_over_C0_sem=("Ck_over_C0", D.sem),
                  n_pairs_total=("n_pairs", "sum")).reset_index())
    rows = []
    for (system, c_M, tau), g in agg.groupby(["system", "c_M", "tau_core_fs"],
                                             sort=False):
        g = g[g["k"] >= 1].sort_values("k")
        if g.empty:
            continue
        y = g["Ck_over_C0_mean"].values.astype(float)
        S = [1.0 + 2.0 * np.sum(y[:n]) for n in range(1, len(y) + 1)]
        ces = (S[-2] + S[-1]) / 2 if len(S) >= 2 else np.nan
        rows.append({"system": system, "c_M": c_M, "tau_core_fs": tau,
                     "C1_over_C0": float(y[0]), "kmax": int(g["k"].max()),
                     "f_eff_cesaro": float(ces)})
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values(["c_M", "tau_core_fs"])


def write_tex(outdir: Path, part: pd.DataFrame, agg: pd.DataFrame,
              mem: pd.DataFrame, primary: str, tau_max: float) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    p = part[part["tau_core_fs"] <= tau_max].sort_values("tau_core_fs")
    L = ["% MAIN -- coring robustness, generated by stage2b_postprocess.py",
         "\\begin{table}[!htbp]", "\\centering",
         "\\caption{Same-walker coring. The partition of $D_{\\mathrm{str}}$ "
         "between rate and correlation depends strongly on what counts as an "
         "event, while the transport collapse does not. Ratios are "
         "dilute/concentrated.}",
         "\\label{tab:coring}", "\\small",
         "\\begin{tabular}{rrrrrr}", "\\toprule",
         "$\\tau_{\\mathrm{core}}$ / fs & $\\Gamma$ ratio & "
         "$\\langle|\\Delta\\mathbf r|^2\\rangle$ ratio & $D_0$ ratio & "
         "$f_{\\mathrm{eff}}$ ratio & $D_{\\mathrm{str}}$ ratio \\\\", "\\midrule"]
    for _, r in p.iterrows():
        L.append(" & ".join([f"{r['tau_core_fs']:.0f}",
                             f"\\num{{{r.get('Gamma_ratio', np.nan):.2f}}}",
                             f"\\num{{{r.get('jsq_ratio', np.nan):.3f}}}",
                             f"\\num{{{r.get('D0_ratio', np.nan):.2f}}}",
                             f"\\num{{{r.get('f_eff_ratio', np.nan):.2f}}}",
                             f"\\num{{{r.get('D_str_ratio', np.nan):.2f}}}"]) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    (outdir / "gen_stage2_coring.tex").write_text("\n".join(L) + "\n")

    if not p.empty:
        dr = p["D_str_ratio"].dropna()
        M = {"CoringDstrMin": f"{dr.min():.1f}", "CoringDstrMax": f"{dr.max():.1f}",
             "CoringTauMax": f"{tau_max:.0f}"}
        for tau, lbl in [(0.0, "Raw"), (200.0, "Cored200")]:
            row = p[np.isclose(p["tau_core_fs"], tau)]
            if not row.empty:
                r = row.iloc[0]
                M[f"Gamma{lbl}Ratio"] = f"{r.get('Gamma_ratio', np.nan):.2f}"
                M[f"Feff{lbl}Ratio"] = f"{r.get('f_eff_ratio', np.nan):.2f}"
        g = agg[(agg["fit_window"] == primary)]
        for tau, lbl in [(200.0, "Cored200")]:
            gg = g[np.isclose(g["tau_core_fs"], tau)].sort_values("c_M")
            if len(gg) >= 2:
                M[f"Feff{lbl}Lo"] = f"{gg['f_eff_mean'].iloc[0]:.3f}"
                M[f"Feff{lbl}Hi"] = f"{gg['f_eff_mean'].iloc[-1]:.3f}"
        if not mem.empty:
            mm = mem[np.isclose(mem["tau_core_fs"], 200.0)].sort_values("c_M")
            if len(mm) >= 2:
                M["C1Cored200Lo"] = f"{mm['C1_over_C0'].iloc[0]:.3f}"
                M["C1Cored200Hi"] = f"{mm['C1_over_C0'].iloc[-1]:.3f}"
        (outdir / "gen_stage2_numbers.tex").write_text(
            "% generated, do not edit\n"
            + "\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in M.items()) + "\n")


def build_invariants(part, val, samp, primary,
                     check_reference: bool = True) -> D.InvariantSet:
    inv = D.InvariantSet(STAGE)

    def tau0():
        if not check_reference:
            return True, "skipped (reference checks disabled for this run)"
        if val.empty:
            return False, "no tau_core = 0 comparison available"
        bad = val[val["status"] == "MISMATCH"]
        return bad.empty, ("tau_core = 0 reproduces Stage 1 for all "
                           f"{len(val)} comparisons" if bad.empty
                           else "; ".join(f"{r['c_M']:g}M {r['quantity']} "
                                          f"{r['deviation_percent']:+.2f}%"
                                          for _, r in bad.iterrows()))
    inv.add("tau0_reproduces_stage1", "the validation point", tau0,
            fatal=check_reference)

    def invariance():
        if part.empty or "D_str_ratio" not in part:
            return False, "not computed (needs >= 2 concentrations)"
        ok = part[part["tau_core_fs"] <= 200]
        v = ok["D_str_ratio"].dropna()
        if v.empty:
            return False, "no data"
        spread = 100.0 * (v.max() - v.min()) / v.mean()
        return spread < 40.0, (f"D_str ratio {v.min():.1f}-{v.max():.1f} over "
                               f"tau <= 200 fs ({spread:.0f}% spread)")
    inv.add("Dstr_ratio_invariant", "transport collapse is not a convention",
            invariance)

    def migration():
        if part.empty:
            return True, "not computed"
        ok = part[part["tau_core_fs"] <= 200]
        if ok.empty or "f_eff_ratio" not in ok:
            return True, "no data"
        f = ok["f_eff_ratio"].dropna()
        g = ok["Gamma_ratio"].dropna()
        return True, (f"f_eff ratio {f.max():.1f} -> {f.min():.1f}, "
                      f"Gamma ratio {g.min():.1f} -> {g.max():.1f} "
                      f"(the partition migrates; report both or neither)")
    inv.add("partition_migrates", "definition dependence, reported not hidden",
            migration)

    def sampled():
        if samp.empty:
            return True, "not computed"
        bad = samp[~samp["adequately_sampled"]]
        if bad.empty:
            return True, "all tau give >= 10 jumps per fit window"
        worst = bad.sort_values("jumps_per_fit_window").head(3)
        return False, ("undersampled: " + "; ".join(
            f"tau={r['tau_core_fs']:g}fs {r['c_M']:g}M "
            f"{r['jumps_per_fit_window']:.1f} jumps" for _, r in worst.iterrows()))
    inv.add("adequate_sampling", "D_str is biased low when jumps are too few",
            sampled)
    return inv


def make_plots(figdir: Path, part, agg, primary) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"  plots skipped: {exc}")
        return
    figdir.mkdir(parents=True, exist_ok=True)
    if not part.empty:
        fig, ax = plt.subplots(figsize=(5.4, 3.8))
        for key, lab in [("D_str_ratio", r"$D_{\rm str}$ ratio (transport)"),
                         ("D0_ratio", r"$D_0$ ratio (rate $\times$ length)"),
                         ("f_eff_ratio", r"$f_{\rm eff}$ ratio (correlation)")]:
            if key in part:
                ax.plot(part["tau_core_fs"], part[key], marker="o", label=lab)
        ax.axhline(1, lw=0.7, color="0.5")
        ax.set_xlabel(r"$\tau_{\rm core}$ / fs")
        ax.set_ylabel("dilute / concentrated ratio")
        ax.legend(frameon=False, fontsize=8)
        fig.tight_layout(); fig.savefig(figdir / "stage2_robustness.pdf"); plt.close(fig)
    g = agg[agg["fit_window"] == primary]
    if not g.empty:
        fig, ax = plt.subplots(figsize=(5.4, 3.8))
        for _s, gg in g.groupby("system", sort=False):
            gg = gg.sort_values("tau_core_fs")
            ax.plot(gg["tau_core_fs"], gg["f_eff_mean"], marker="o",
                    label=f"{gg['c_M'].iloc[0]:g} M")
        ax.set_xlabel(r"$\tau_{\rm core}$ / fs"); ax.set_ylabel(r"$f_{\rm eff}$")
        ax.set_yscale("log"); ax.legend(frameon=False, fontsize=7, ncol=2)
        fig.tight_layout(); fig.savefig(figdir / "stage2_feff_vs_tau.pdf"); plt.close(fig)
    print(f"  figures -> {figdir}")


def main() -> None:
    ap = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--indir", required=True, type=Path)
    ap.add_argument("--stage1", type=Path, default=None,
                    help="Stage 1 variant dir, for the tau_core=0 validation.")
    ap.add_argument("--outdir", type=Path, default=None)
    ap.add_argument("--figdir", type=Path, default=None)
    ap.add_argument("--texdir", type=Path, default=None)
    ap.add_argument("--primary-window", default=None)
    ap.add_argument("--tau-max-main", type=float, default=200.0,
                    help="Largest tau_core quoted in the main text; beyond this "
                         "the concentrated system is undersampled.")
    ap.add_argument("--make-plots", action="store_true")
    ap.add_argument("--write-tex", action="store_true")
    ap.add_argument("--no-reference-checks", action="store_true",
                    help="For synthetic or truncated test runs only.")
    args = ap.parse_args()

    indir = args.indir.resolve()
    outdir = (args.outdir or indir / "postprocessed").resolve()
    outdir.mkdir(parents=True, exist_ok=True)

    t = read_stage2(indir)
    blocks = t["blocks"]
    windows = D.sort_windows(blocks["fit_window"].unique())
    primary = D.choose_primary_window(windows, requested=args.primary_window)
    fit_max = D.parse_window(primary)[1]

    print("#" * 90)
    print(f"STAGE 2b — CORING POSTPROCESSING   (definitions v{D.__version__})")
    print(f"  input   : {indir}")
    print(f"  primary : {primary}")
    print("#" * 90)

    agg = aggregate(blocks)
    part = partition_vs_tau(agg, primary)
    samp = sampling_table(agg, fit_max, primary)
    val = tau0_validation(agg, primary, args.stage1.resolve() if args.stage1 else None)
    mem = memory_vs_tau(t["jumpcorr"])

    for name, df in [("compact", agg), ("partition_vs_tau", part),
                     ("sampling", samp), ("tau0_validation", val),
                     ("memory_vs_tau", mem), ("diagnostics", t["diagnostics"])]:
        if df is not None and not df.empty:
            df.to_csv(outdir / f"stage2_{name}.csv", index=False)
            print(f"  wrote stage2_{name}.csv  rows={len(df):,}")

    if args.write_tex and not part.empty:
        write_tex(args.texdir or outdir / "tex", part, agg, mem, primary,
                  args.tau_max_main)
        print(f"  LaTeX -> {args.texdir or outdir / 'tex'}")
    if args.make_plots:
        make_plots(args.figdir or outdir / "figures", part, agg, primary)

    if not val.empty:
        print("\nTAU_CORE = 0 VALIDATION AGAINST STAGE 1")
        print(val.to_string(index=False, float_format=lambda v: f"{v:.6g}"))
    if not part.empty:
        print("\nPARTITION vs TAU_CORE  (dilute/concentrated ratios)")
        cols = [c for c in ["tau_core_fs", "Gamma_ratio", "jsq_ratio", "D0_ratio",
                            "f_eff_ratio", "D_str_ratio", "budget_residual_percent"]
                if c in part.columns]
        print(part[cols].to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    else:
        print("\nPARTITION vs TAU_CORE: not computed (needs >= 2 concentrations)")
    if not mem.empty:
        print("\nDIRECTIONAL MEMORY vs TAU_CORE (C1/C0)")
        piv = mem.pivot_table(index="tau_core_fs", columns="c_M",
                              values="C1_over_C0")
        print(piv.to_string(float_format=lambda v: f"{v:.3f}"))

    if args.no_reference_checks:
        print("\n  NOTE: reference checks disabled. Not for the manuscript.")
    inv = build_invariants(part, val, samp, primary,
                           check_reference=not args.no_reference_checks)
    inv.run(verbose=True)
    inv.to_frame().to_csv(outdir / "stage2_postprocess_invariants.csv", index=False)
    print(f"\nSTAGE 2b complete -> {outdir}")


if __name__ == "__main__":
    main()
