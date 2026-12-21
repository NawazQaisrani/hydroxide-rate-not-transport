#!/usr/bin/env python3
"""
stage3b_postprocess.py — STAGE 3 block-first postprocessing.

The postprocessor answers four separate questions without conflating them:

1. Population: how does the equilibrium hydroxide environment change with KOH?
2. Enrichment: are transfer events enriched in low-coordinate configurations?
3. Fate: do successful/forward events differ from backhops at fixed concentration?
4. Gate: does a binary pre-event state alter fate probabilities within the same
   concentration and block?

All uncertainties are SEMs over 1 ns blocks. Event rows are never treated as
independent samples. Across-concentration trends are reported separately from
within-concentration conditional effects.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import definitions as D  # noqa: E402

STAGE = "stage3b_postprocess"
STAGE_VERSION = "1.0.0-candidate"
SOURCE_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
FATES = ("backhop", "single", "forward")
ALL_FATES = FATES + ("both", "end")
GATES = ("low_coord", "K_capped", "OH_crowded", "ion_contact")


# =============================================================================
# Input and statistics
# =============================================================================


def read_stage3(indir: Path) -> Dict[str, pd.DataFrame]:
    keys = [
        "population_blocks", "population_hist_blocks", "event_blocks",
        "by_fate_blocks", "gate_blocks", "diagnostics",
    ]
    out: Dict[str, pd.DataFrame] = {}
    for key in keys:
        direct = indir / f"stage3_{key}.csv"
        if direct.exists():
            out[key] = pd.read_csv(direct)
            continue
        paths = [indir / system / f"stage3_{key}.csv"
                 for system in D.SYSTEM_ORDER]
        parts = [pd.read_csv(path) for path in paths if path.exists()]
        out[key] = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()

    required = ["population_blocks", "event_blocks", "by_fate_blocks",
                "gate_blocks", "diagnostics"]
    missing = [key for key in required if out[key].empty]
    if missing:
        raise SystemExit(f"Missing/empty Stage 3 inputs under {indir}: {missing}")

    found = [s for s in D.SYSTEM_ORDER
             if s in set(out["diagnostics"]["system"])]
    absent = [s for s in D.SYSTEM_ORDER if s not in found]
    print(f"  systems found  : {found}")
    if absent:
        print(f"  SYSTEMS MISSING: {absent}")
    return out


def mean_sem(values: Iterable[float]) -> Tuple[float, float, int]:
    return D.mean_sem_n(np.asarray(list(values), dtype=float))


def aggregate_blocks(df: pd.DataFrame, group_cols: Sequence[str],
                     value_cols: Sequence[str],
                     count_sums: Sequence[str] = ()) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []
    for keys, g in df.groupby(list(group_cols), sort=False, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        rec: Dict[str, object] = dict(zip(group_cols, keys))
        rec["n_blocks"] = int(g["block"].nunique()) if "block" in g else len(g)
        for col in value_cols:
            if col not in g:
                continue
            m, s, n = mean_sem(pd.to_numeric(g[col], errors="coerce"))
            rec[f"{col}_mean"] = m
            rec[f"{col}_sem"] = s
            rec[f"{col}_nblocks"] = n
        for col in count_sums:
            if col in g:
                rec[f"{col}_total"] = int(pd.to_numeric(
                    g[col], errors="coerce").fillna(0).sum())
        rows.append(rec)
    return D.order_by_system(pd.DataFrame(rows))


def safe_ratio(num: float, den: float) -> float:
    return float(num / den) if np.isfinite(num) and np.isfinite(den) and den != 0 else np.nan


# =============================================================================
# Main tables
# =============================================================================


def population_summary(pop: pd.DataFrame) -> pd.DataFrame:
    values = [
        c for c in [
            "nacc", "low_coord", "K_capped", "OH_crowded", "ion_contact",
            "n_watO", "n_cat", "n_OH", "f_wat", "f_cat", "f_OH",
            "n_ion", "f_ion",
        ] if c in pop.columns
    ]
    return aggregate_blocks(
        pop, ["system", "c_M", "r_cut_A"], values,
        count_sums=["n_observations"]
    ).sort_values(["c_M", "r_cut_A"]).reset_index(drop=True)


def population_hist_summary(hist: pd.DataFrame) -> pd.DataFrame:
    if hist.empty:
        return pd.DataFrame()
    return aggregate_blocks(
        hist, ["system", "c_M", "nacc_bin"], ["probability"],
        count_sums=["n_observations"]
    ).sort_values(["c_M", "nacc_bin"]).reset_index(drop=True)


def event_summary(ev: pd.DataFrame) -> pd.DataFrame:
    values = [
        c for c in ev.columns
        if c not in {
            "system", "c_M", "n_OH", "block", "commitment_ps",
            "n_events", "n_classifiable",
        }
        and not c.startswith("N_")
        and pd.api.types.is_numeric_dtype(ev[c])
    ]
    counts = ["n_events", "n_classifiable"] + [f"N_{f}" for f in ALL_FATES]
    return aggregate_blocks(
        ev, ["system", "c_M", "commitment_ps"], values, counts
    ).sort_values(["c_M", "commitment_ps"]).reset_index(drop=True)


def by_fate_summary(df: pd.DataFrame) -> pd.DataFrame:
    values = [
        c for c in df.columns
        if c not in {
            "system", "c_M", "block", "commitment_ps", "fate",
            "r_cut_A", "n_events",
        }
        and pd.api.types.is_numeric_dtype(df[c])
    ]
    return aggregate_blocks(
        df, ["system", "c_M", "commitment_ps", "fate", "r_cut_A"],
        values, count_sums=["n_events"]
    ).sort_values(
        ["c_M", "commitment_ps", "r_cut_A", "fate"]
    ).reset_index(drop=True)


def gate_summary(df: pd.DataFrame) -> pd.DataFrame:
    values = [
        c for c in df.columns
        if c not in {
            "system", "c_M", "block", "commitment_ps", "gate", "state",
            "n_events", "n_classifiable",
        }
        and not c.startswith("N_")
        and pd.api.types.is_numeric_dtype(df[c])
    ]
    counts = ["n_events", "n_classifiable"] + [f"N_{f}" for f in ALL_FATES]
    return aggregate_blocks(
        df, ["system", "c_M", "commitment_ps", "gate", "state"],
        values, count_sums=counts
    ).sort_values(
        ["c_M", "commitment_ps", "gate", "state"]
    ).reset_index(drop=True)


def gate_contrasts(gate_blocks: pd.DataFrame) -> pd.DataFrame:
    """Paired state-1 minus state-0 contrasts within each physical block."""
    probability_cols = [
        c for c in [
            "P_backhop_classifiable", "P_single_classifiable",
            "P_forward_classifiable", "P_backhop", "P_single", "P_forward",
        ] if c in gate_blocks.columns
    ]
    rows: List[Dict[str, object]] = []
    for (system, c_M, tc, gate), g in gate_blocks.groupby(
            ["system", "c_M", "commitment_ps", "gate"], sort=False):
        rec: Dict[str, object] = {
            "system": system, "c_M": float(c_M),
            "commitment_ps": float(tc), "gate": gate,
            "n_events_state0": int(g.loc[g["state"] == 0, "n_events"].sum()),
            "n_events_state1": int(g.loc[g["state"] == 1, "n_events"].sum()),
        }
        used_blocks: set[int] = set()
        for col in probability_cols:
            p = g.pivot_table(index="block", columns="state", values=col,
                              aggfunc="first")
            if 0 not in p.columns or 1 not in p.columns:
                rec[f"delta_{col}"] = np.nan
                rec[f"delta_{col}_sem"] = np.nan
                rec[f"delta_{col}_nblocks"] = 0
                continue
            d = p[1] - p[0]
            m, s, n = mean_sem(d)
            rec[f"delta_{col}"] = m
            rec[f"delta_{col}_sem"] = s
            rec[f"delta_{col}_nblocks"] = n
            used_blocks.update(int(x) for x in d.dropna().index)
        rec["n_paired_blocks"] = len(used_blocks)
        rows.append(rec)
    return D.order_by_system(pd.DataFrame(rows)).sort_values(
        ["c_M", "commitment_ps", "gate"]
    ).reset_index(drop=True)


def presolvation_enrichment(pop_blocks: pd.DataFrame,
                            event_blocks: pd.DataFrame,
                            fate_blocks: pd.DataFrame,
                            canonical_r: float) -> pd.DataFrame:
    """Block-paired event/population enrichment in low coordination."""
    pop = pop_blocks[np.isclose(pop_blocks["r_cut_A"], canonical_r)][
        ["system", "c_M", "block", "nacc", "low_coord"]
    ].rename(columns={"nacc": "population_nacc",
                      "low_coord": "population_P_low"})

    rows: List[Dict[str, object]] = []

    def reduce_scope(merged: pd.DataFrame, keys: Dict[str, object]) -> None:
        if merged.empty:
            return
        merged = merged.copy()
        merged["delta_nacc"] = merged["event_nacc"] - merged["population_nacc"]
        merged["delta_P_low"] = merged["event_P_low"] - merged["population_P_low"]
        merged["enrichment_low"] = merged.apply(
            lambda r: safe_ratio(r["event_P_low"], r["population_P_low"]), axis=1
        )
        rec = dict(keys)
        rec["n_paired_blocks"] = int(merged["block"].nunique())
        for col in [
            "population_nacc", "event_nacc", "delta_nacc",
            "population_P_low", "event_P_low", "delta_P_low",
            "enrichment_low",
        ]:
            m, s, n = mean_sem(merged[col])
            rec[f"{col}_mean"] = m
            rec[f"{col}_sem"] = s
            rec[f"{col}_nblocks"] = n
        rows.append(rec)

    overall = event_blocks[[
        "system", "c_M", "block", "commitment_ps", "pre_nacc", "pre_low_coord"
    ]].rename(columns={"pre_nacc": "event_nacc",
                       "pre_low_coord": "event_P_low"})
    for (system, c_M, tc), g in overall.groupby(
            ["system", "c_M", "commitment_ps"], sort=False):
        reduce_scope(g.merge(pop, on=["system", "c_M", "block"], how="inner"), {
            "system": system, "c_M": float(c_M), "commitment_ps": float(tc),
            "scope": "all_events", "fate": "all",
        })

    f = fate_blocks[
        fate_blocks["fate"].isin(FATES)
        & np.isclose(fate_blocks["r_cut_A"], canonical_r)
    ][[
        "system", "c_M", "block", "commitment_ps", "fate",
        "pre_nacc", "pre_low_coord",
    ]].rename(columns={"pre_nacc": "event_nacc",
                       "pre_low_coord": "event_P_low"})
    for (system, c_M, tc, fate), g in f.groupby(
            ["system", "c_M", "commitment_ps", "fate"], sort=False):
        reduce_scope(g.merge(pop, on=["system", "c_M", "block"], how="inner"), {
            "system": system, "c_M": float(c_M), "commitment_ps": float(tc),
            "scope": "by_fate", "fate": fate,
        })

    return D.order_by_system(pd.DataFrame(rows)).sort_values(
        ["c_M", "commitment_ps", "scope", "fate"]
    ).reset_index(drop=True)


def commitment_sensitivity(events: pd.DataFrame, gates: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []
    for _, r in events.iterrows():
        rows.append({
            "system": r["system"], "c_M": r["c_M"],
            "commitment_ps": r["commitment_ps"], "scope": "overall",
            "gate": "none", "state": -1,
            "P_backhop_mean": r.get("P_backhop_classifiable_mean", np.nan),
            "P_backhop_sem": r.get("P_backhop_classifiable_sem", np.nan),
            "P_single_mean": r.get("P_single_classifiable_mean", np.nan),
            "P_single_sem": r.get("P_single_classifiable_sem", np.nan),
            "P_forward_mean": r.get("P_forward_classifiable_mean", np.nan),
            "P_forward_sem": r.get("P_forward_classifiable_sem", np.nan),
            "n_events_total": r.get("n_events_total", np.nan),
        })
    for _, r in gates.iterrows():
        rows.append({
            "system": r["system"], "c_M": r["c_M"],
            "commitment_ps": r["commitment_ps"], "scope": "gate_state",
            "gate": r["gate"], "state": r["state"],
            "P_backhop_mean": r.get("P_backhop_classifiable_mean", np.nan),
            "P_backhop_sem": r.get("P_backhop_classifiable_sem", np.nan),
            "P_single_mean": r.get("P_single_classifiable_mean", np.nan),
            "P_single_sem": r.get("P_single_classifiable_sem", np.nan),
            "P_forward_mean": r.get("P_forward_classifiable_mean", np.nan),
            "P_forward_sem": r.get("P_forward_classifiable_sem", np.nan),
            "n_events_total": r.get("n_events_total", np.nan),
        })
    return D.order_by_system(pd.DataFrame(rows)).sort_values(
        ["c_M", "scope", "gate", "state", "commitment_ps"]
    ).reset_index(drop=True)


def fate_pair_contrasts(fate_blocks: pd.DataFrame, primary_tc: float,
                        canonical_r: float) -> pd.DataFrame:
    g = fate_blocks[
        fate_blocks["fate"].isin(FATES)
        & np.isclose(fate_blocks["commitment_ps"], primary_tc)
        & np.isclose(fate_blocks["r_cut_A"], canonical_r)
    ]
    values = [
        c for c in [
            "pre_nacc", "pre_low_coord", "d_AB_pre_A",
            "B_to_A_angle_deg_pre", "B_to_A_is_hbond_pre",
            "n_watO", "n_cat", "n_OH", "f_wat", "f_ion",
        ] if c in g.columns
    ]
    pairs = [("single", "backhop"), ("forward", "backhop"),
             ("forward", "single")]
    rows: List[Dict[str, object]] = []
    for (system, c_M), gg in g.groupby(["system", "c_M"], sort=False):
        for a, b in pairs:
            rec = {"system": system, "c_M": float(c_M),
                   "fate_A": a, "fate_B": b}
            used: set[int] = set()
            for col in values:
                p = gg.pivot_table(index="block", columns="fate", values=col,
                                   aggfunc="first")
                if a not in p.columns or b not in p.columns:
                    rec[f"delta_{col}"] = np.nan
                    rec[f"delta_{col}_sem"] = np.nan
                    rec[f"delta_{col}_nblocks"] = 0
                    continue
                d = p[a] - p[b]
                m, s, n = mean_sem(d)
                rec[f"delta_{col}"] = m
                rec[f"delta_{col}_sem"] = s
                rec[f"delta_{col}_nblocks"] = n
                used.update(int(x) for x in d.dropna().index)
            rec["n_paired_blocks"] = len(used)
            rows.append(rec)
    return D.order_by_system(pd.DataFrame(rows)).sort_values(
        ["c_M", "fate_A", "fate_B"]
    ).reset_index(drop=True)


def cutoff_robustness(pop_summary_df: pd.DataFrame,
                      fate_summary_df: pd.DataFrame,
                      primary_tc: float) -> pd.DataFrame:
    """High-minus-low concentration changes as a function of shell cutoff."""
    rows: List[Dict[str, object]] = []
    for scope, frame, fate in [
        ("population", pop_summary_df, "population"),
        ("backhop", fate_summary_df[
            fate_summary_df["fate"].eq("backhop")
            & np.isclose(fate_summary_df["commitment_ps"], primary_tc)
        ], "backhop"),
        ("single", fate_summary_df[
            fate_summary_df["fate"].eq("single")
            & np.isclose(fate_summary_df["commitment_ps"], primary_tc)
        ], "single"),
        ("forward", fate_summary_df[
            fate_summary_df["fate"].eq("forward")
            & np.isclose(fate_summary_df["commitment_ps"], primary_tc)
        ], "forward"),
    ]:
        if frame.empty:
            continue
        for rcut, g in frame.groupby("r_cut_A"):
            g = g.sort_values("c_M")
            lo, hi = g.iloc[0], g.iloc[-1]
            for base in ["n_watO", "n_cat", "n_OH", "f_wat", "f_ion"]:
                col = f"{base}_mean"
                if col not in g:
                    continue
                rows.append({
                    "scope": scope, "fate": fate, "r_cut_A": float(rcut),
                    "quantity": base,
                    "c_low_M": float(lo["c_M"]), "c_high_M": float(hi["c_M"]),
                    "low_value": float(lo[col]), "high_value": float(hi[col]),
                    "high_minus_low": float(hi[col] - lo[col]),
                })
    return pd.DataFrame(rows).sort_values(
        ["scope", "quantity", "r_cut_A"]
    ).reset_index(drop=True)


def gate_verdict(gate_contrast_df: pd.DataFrame,
                 fate_contrast_df: pd.DataFrame,
                 primary_tc: float) -> pd.DataFrame:
    low = gate_contrast_df[
        gate_contrast_df["gate"].eq("low_coord")
        & np.isclose(gate_contrast_df["commitment_ps"], primary_tc)
    ].copy()
    fb = fate_contrast_df[
        fate_contrast_df["fate_A"].eq("forward")
        & fate_contrast_df["fate_B"].eq("backhop")
    ].copy()
    cols = [
        "system", "c_M", "delta_pre_nacc", "delta_pre_nacc_sem",
        "delta_pre_low_coord", "delta_pre_low_coord_sem",
    ]
    fb = fb[[c for c in cols if c in fb.columns]]
    out = low.merge(fb, on=["system", "c_M"], how="outer")

    out["delta_Pforward_lowcoord"] = out.get(
        "delta_P_forward_classifiable", np.nan
    )
    out["delta_Pforward_lowcoord_sem"] = out.get(
        "delta_P_forward_classifiable_sem", np.nan
    )
    out["z_Pforward_lowcoord"] = (
        out["delta_Pforward_lowcoord"]
        / out["delta_Pforward_lowcoord_sem"].replace(0, np.nan)
    )
    out["z_nacc_forward_minus_backhop"] = (
        out.get("delta_pre_nacc", np.nan)
        / out.get("delta_pre_nacc_sem", pd.Series(np.nan, index=out.index)).replace(0, np.nan)
    )
    out["direction_lowcoord_increases_forward"] = (
        out["delta_Pforward_lowcoord"] > 0
    )
    out["direction_forward_is_less_coordinated"] = (
        out.get("delta_pre_nacc", np.nan) < 0
    )
    out["significant_lowcoord_gate"] = out["z_Pforward_lowcoord"].abs() >= 2
    out["significant_fate_structure"] = (
        out["z_nacc_forward_minus_backhop"].abs() >= 2
    )
    out["presolvation_evidence"] = np.select(
        [
            out["direction_lowcoord_increases_forward"]
            & out["direction_forward_is_less_coordinated"]
            & (out["significant_lowcoord_gate"] | out["significant_fate_structure"]),
            out["direction_lowcoord_increases_forward"]
            & out["direction_forward_is_less_coordinated"],
        ],
        ["supported", "directionally_consistent"],
        default="not_supported",
    )
    return D.order_by_system(out).sort_values("c_M").reset_index(drop=True)


# =============================================================================
# Plotting and LaTeX
# =============================================================================


def make_plots(outdir: Path, figdir: Path, population: pd.DataFrame,
               by_fate: pd.DataFrame, gate_contrasts_df: pd.DataFrame,
               events: pd.DataFrame, cutoff: pd.DataFrame,
               primary_tc: float, canonical_r: float) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figdir.mkdir(parents=True, exist_ok=True)

    def save(name: str) -> None:
        plt.tight_layout()
        plt.savefig(figdir / name)
        plt.close()

    p = population[np.isclose(population["r_cut_A"], canonical_r)].sort_values("c_M")
    if len(p):
        fig, ax1 = plt.subplots(figsize=(6.4, 4.2))
        ax1.errorbar(p["c_M"], p["nacc_mean"], yerr=p["nacc_sem"],
                     marker="o", capsize=3, label=r"$\langle n_{acc}\rangle$")
        ax1.set_xlabel("KOH concentration / M")
        ax1.set_ylabel(r"$\langle n_{acc}\rangle$")
        ax2 = ax1.twinx()
        ax2.errorbar(p["c_M"], p["low_coord_mean"],
                     yerr=p["low_coord_sem"], marker="s", capsize=3,
                     linestyle="--", label=r"$P(n_{acc}\leq3)$")
        ax2.set_ylabel(r"$P(n_{acc}\leq3)$")
        save("stage3_population_gate.pdf")

    f = by_fate[
        by_fate["fate"].isin(FATES)
        & np.isclose(by_fate["commitment_ps"], primary_tc)
        & np.isclose(by_fate["r_cut_A"], canonical_r)
    ]
    if len(f):
        plt.figure(figsize=(6.4, 4.2))
        for fate in FATES:
            g = f[f["fate"] == fate].sort_values("c_M")
            plt.errorbar(g["c_M"], g["pre_nacc_mean"],
                         yerr=g["pre_nacc_sem"], marker="o", capsize=3,
                         label=fate)
        plt.xlabel("KOH concentration / M")
        plt.ylabel(r"pre-event $\langle n_{acc}\rangle$")
        plt.legend()
        save("stage3_pre_nacc_by_fate.pdf")

    gc = gate_contrasts_df[
        np.isclose(gate_contrasts_df["commitment_ps"], primary_tc)
    ]
    if len(gc):
        plt.figure(figsize=(7.2, 4.4))
        for gate in GATES:
            g = gc[gc["gate"] == gate].sort_values("c_M")
            if g.empty:
                continue
            plt.errorbar(g["c_M"], g["delta_P_forward_classifiable"],
                         yerr=g["delta_P_forward_classifiable_sem"],
                         marker="o", capsize=3, label=gate)
        plt.axhline(0.0, linewidth=0.8)
        plt.xlabel("KOH concentration / M")
        plt.ylabel(r"$\Delta P_{forward}$ (state 1 - state 0)")
        plt.legend()
        save("stage3_gate_effects.pdf")

    if len(events):
        plt.figure(figsize=(6.4, 4.2))
        for c in sorted(events["c_M"].unique()):
            g = events[events["c_M"] == c].sort_values("commitment_ps")
            plt.plot(g["commitment_ps"], g["P_forward_classifiable_mean"],
                     marker="o", label=f"{c:g} M")
        plt.xlabel("commitment time / ps")
        plt.ylabel(r"$P_{forward}$")
        plt.legend(ncol=2, fontsize=8)
        save("stage3_commitment_sensitivity.pdf")

    cr = cutoff[(cutoff["scope"] == "population")
                & (cutoff["quantity"].isin(["f_wat", "f_ion"]))]
    if len(cr):
        plt.figure(figsize=(6.4, 4.2))
        for q in ["f_wat", "f_ion"]:
            g = cr[cr["quantity"] == q].sort_values("r_cut_A")
            plt.plot(g["r_cut_A"], g["high_minus_low"], marker="o", label=q)
        plt.axhline(0.0, linewidth=0.8)
        plt.xlabel("local-shell cutoff / A")
        plt.ylabel("high minus low concentration")
        plt.legend()
        save("stage3_cutoff_robustness.pdf")


def write_tex(texdir: Path, events: pd.DataFrame, population: pd.DataFrame,
              verdict: pd.DataFrame, primary_tc: float,
              canonical_r: float) -> None:
    texdir.mkdir(parents=True, exist_ok=True)
    p = population[np.isclose(population["r_cut_A"], canonical_r)].sort_values("c_M")
    e = events[np.isclose(events["commitment_ps"], primary_tc)].sort_values("c_M")

    lines = [
        "% Auto-generated by stage3b_postprocess.py",
        r"\begin{tabular}{lrrrr}",
        r"\toprule",
        r"$c$ / M & $\langle n_{acc}\rangle$ & $P(n_{acc}\leq3)$ & "
        r"$P_{back}$ & $P_{fwd}$ \\",
        r"\midrule",
    ]
    merged = p.merge(e, on=["system", "c_M"], suffixes=("_pop", "_event"))
    for _, r in merged.iterrows():
        lines.append(
            f"{r['c_M']:.2f} & {r['nacc_mean']:.3f} & "
            f"{r['low_coord_mean']:.3f} & "
            f"{r['P_backhop_classifiable_mean']:.3f} & "
            f"{r['P_forward_classifiable_mean']:.3f} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    (texdir / "gen_stage3_population_and_fate.tex").write_text("\n".join(lines) + "\n")

    supported = int((verdict["presolvation_evidence"] == "supported").sum())
    consistent = int(verdict["presolvation_evidence"].isin(
        ["supported", "directionally_consistent"]).sum())
    numbers = [
        "% Auto-generated by stage3b_postprocess.py",
        f"\\newcommand{{\\StageThreePrimaryCommitment}}{{{primary_tc:g}}}",
        f"\\newcommand{{\\StageThreeCanonicalShell}}{{{canonical_r:g}}}",
        f"\\newcommand{{\\StageThreeSupportedSystems}}{{{supported}}}",
        f"\\newcommand{{\\StageThreeConsistentSystems}}{{{consistent}}}",
    ]
    (texdir / "gen_stage3_numbers.tex").write_text("\n".join(numbers) + "\n")


# =============================================================================
# Invariants and main
# =============================================================================


def build_invariants(data: Dict[str, pd.DataFrame], primary_tc: float,
                     canonical_r: float) -> D.InvariantSet:
    inv = D.InvariantSet(STAGE)
    pop = data["population"]
    events = data["events"]
    by_fate = data["by_fate"]
    gate_contrasts_df = data["gate_contrasts"]
    enrichment = data["enrichment"]
    diagnostics = data["diagnostics"]

    inv.add(
        "concentration_series_complete", "all six systems",
        lambda: (set(diagnostics["system"]) == set(D.SYSTEM_ORDER),
                 f"found={sorted(set(diagnostics['system']))}"), fatal=True)

    inv.add(
        "diagnostics_one_per_system", "no recursive self-ingestion",
        lambda: (len(diagnostics) == len(D.SYSTEM_ORDER),
                 f"rows={len(diagnostics)}"), fatal=True)

    def primary_present():
        got = set(events[np.isclose(events["commitment_ps"], primary_tc)]["system"])
        return got == set(D.SYSTEM_ORDER), f"found={sorted(got)}"
    inv.add("primary_commitment_complete", "primary fate table is complete",
            primary_present, fatal=True)

    def fate_prob():
        g = events[np.isclose(events["commitment_ps"], primary_tc)]
        s = g[[f"P_{f}_classifiable_mean" for f in FATES]].sum(axis=1)
        err = float(np.nanmax(np.abs(s - 1.0)))
        return err < 1e-10, f"max |sumP-1|={err:.2e}"
    inv.add("classifiable_probability_closure", "back+single+forward=1",
            fate_prob, fatal=True)

    def cutoff_independent():
        g = by_fate[
            by_fate["fate"].isin(FATES)
            & np.isclose(by_fate["commitment_ps"], primary_tc)
        ]
        spread = 0.0
        for (_s, f), gg in g.groupby(["system", "fate"]):
            spread = max(spread, float(gg.groupby("r_cut_A")["pre_nacc_mean"].mean().max()
                                       - gg.groupby("r_cut_A")["pre_nacc_mean"].mean().min()))
        return spread < 1e-12, f"max nacc cutoff spread={spread:.2e}"
    inv.add("cutoff_scan_consistent", "nacc is independent of local-shell cutoff",
            cutoff_independent, fatal=True)

    def enrichment_ok():
        g = enrichment[
            enrichment["scope"].eq("all_events")
            & np.isclose(enrichment["commitment_ps"], primary_tc)
        ]
        return (len(g) == len(D.SYSTEM_ORDER)
                and np.isfinite(g["enrichment_low_mean"]).all()), (
            f"rows={len(g)}, finite={np.isfinite(g.get('enrichment_low_mean', np.nan)).sum()}")
    inv.add("presolvation_enrichment_computed", "event/population comparison exists",
            enrichment_ok, fatal=True)

    def gate_pairs():
        g = gate_contrasts_df[np.isclose(
            gate_contrasts_df["commitment_ps"], primary_tc
        )]
        expected = len(D.SYSTEM_ORDER) * len(GATES)
        low = g[g["gate"] == "low_coord"]
        low_ok = (len(low) == len(D.SYSTEM_ORDER)
                  and bool((low["n_paired_blocks"] > 0).all()))
        paired = int((g["n_paired_blocks"] > 0).sum())
        return (len(g) == expected and low_ok), (
            f"rows={len(g)}/{expected}, all-gate paired={paired}/{expected}; "
            f"low-coordinate paired={int((low['n_paired_blocks'] > 0).sum())}/"
            f"{len(D.SYSTEM_ORDER)}. Structurally absent ion states are allowed.")
    inv.add("within_concentration_gate_tests_complete",
            "the primary low-coordinate gate has both states in every system",
            gate_pairs)

    def fingerprint():
        h = diagnostics["event_fingerprint_sha256_complete"].astype(str)
        unique = h.nunique() == len(h)
        return h.str.len().eq(64).all() and unique, (
            f"valid={h.str.len().eq(64).sum()}/{len(h)}, unique={unique}")
    inv.add("event_fingerprints_present", "shared Stage 3-5 event identity",
            fingerprint, fatal=True)

    def aliasing():
        x = pd.to_numeric(
            diagnostics["max_set_walker_disagreement_blockmean"], errors="coerce"
        ).dropna()
        vmax = float(x.max()) if len(x) else 0.0
        return vmax < 0.05, f"max block disagreement={vmax:.3%}"
    inv.add("walker_aliasing_reported", "walker-resolved fate is the canonical result",
            aliasing)

    return inv


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Stage 3b: block-first transfer-gate postprocessing.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--indir", required=True, type=Path)
    ap.add_argument("--outdir", type=Path, default=None)
    ap.add_argument("--figdir", type=Path, default=None)
    ap.add_argument("--texdir", type=Path, default=None)
    ap.add_argument("--primary-commitment-ps", type=float, default=1.0)
    ap.add_argument("--canonical-r-cut-A", type=float, default=4.5)
    ap.add_argument("--make-plots", action="store_true")
    ap.add_argument("--write-tex", action="store_true")
    args = ap.parse_args()

    indir = args.indir.resolve()
    outdir = (args.outdir.resolve() if args.outdir
              else indir / "postprocessed")
    figdir = (args.figdir.resolve() if args.figdir
              else outdir / "figures")
    texdir = (args.texdir.resolve() if args.texdir
              else outdir / "tex")
    outdir.mkdir(parents=True, exist_ok=True)

    raw = read_stage3(indir)
    print("#" * 100)
    print(f"STAGE 3b — TRANSFER-GATE POSTPROCESSING v{STAGE_VERSION} "
          f"(definitions v{D.__version__})")
    print(f"  input    : {indir}")
    print(f"  output   : {outdir}")
    print(f"  primary  : {args.primary_commitment_ps:g} ps")
    print(f"  shell    : {args.canonical_r_cut_A:g} A")
    print("#" * 100)

    population = population_summary(raw["population_blocks"])
    population_hist = population_hist_summary(raw["population_hist_blocks"])
    events = event_summary(raw["event_blocks"])
    by_fate = by_fate_summary(raw["by_fate_blocks"])
    gates = gate_summary(raw["gate_blocks"])
    gate_contrasts_df = gate_contrasts(raw["gate_blocks"])
    enrichment = presolvation_enrichment(
        raw["population_blocks"], raw["event_blocks"],
        raw["by_fate_blocks"], args.canonical_r_cut_A
    )
    sensitivity = commitment_sensitivity(events, gates)
    fate_contrasts_df = fate_pair_contrasts(
        raw["by_fate_blocks"], args.primary_commitment_ps,
        args.canonical_r_cut_A
    )
    cutoff = cutoff_robustness(
        population, by_fate, args.primary_commitment_ps
    )
    verdict = gate_verdict(
        gate_contrasts_df, fate_contrasts_df,
        args.primary_commitment_ps
    )
    diagnostics = D.order_by_system(raw["diagnostics"])

    outputs = {
        "stage3_population.csv": population,
        "stage3_population_hist.csv": population_hist,
        "stage3_event_summary.csv": events,
        "stage3_by_fate.csv": by_fate,
        "stage3_gate_conditional.csv": gates,
        "stage3_gate_contrasts.csv": gate_contrasts_df,
        "stage3_presolvation_enrichment.csv": enrichment,
        "stage3_commitment_sensitivity.csv": sensitivity,
        "stage3_fate_contrasts.csv": fate_contrasts_df,
        "stage3_cutoff_robustness.csv": cutoff,
        "stage3_gate_verdict.csv": verdict,
        "stage3_diagnostics.csv": diagnostics,
    }
    for name, table in outputs.items():
        table.to_csv(outdir / name, index=False)
        print(f"  wrote {name}  rows={len(table):,}")

    if args.make_plots:
        make_plots(
            outdir, figdir, population, by_fate, gate_contrasts_df,
            events, cutoff, args.primary_commitment_ps,
            args.canonical_r_cut_A
        )
        print(f"  figures -> {figdir}")
    if args.write_tex:
        write_tex(
            texdir, events, population, verdict,
            args.primary_commitment_ps, args.canonical_r_cut_A
        )
        print(f"  LaTeX -> {texdir}")

    print("\nPOPULATION AT CANONICAL SHELL")
    p = population[np.isclose(
        population["r_cut_A"], args.canonical_r_cut_A
    )].sort_values("c_M")
    cols = [
        c for c in [
            "system", "c_M", "n_blocks", "nacc_mean", "nacc_sem",
            "low_coord_mean", "low_coord_sem", "n_watO_mean",
            "n_cat_mean", "n_OH_mean", "f_wat_mean", "f_ion_mean",
        ] if c in p
    ]
    print(p[cols].to_string(index=False, float_format=lambda x: f"{x:.5f}"))

    print("\nPRIMARY FATE PROBABILITIES")
    e = events[np.isclose(
        events["commitment_ps"], args.primary_commitment_ps
    )].sort_values("c_M")
    cols = [
        c for c in [
            "system", "c_M", "Gamma_raw_per_OH_ps_mean",
            "P_backhop_classifiable_mean", "P_single_classifiable_mean",
            "P_forward_classifiable_mean", "n_events_total",
        ] if c in e
    ]
    print(e[cols].to_string(index=False, float_format=lambda x: f"{x:.5f}"))

    print("\nPRESOLVATION VERDICT")
    cols = [
        c for c in [
            "system", "c_M", "delta_Pforward_lowcoord",
            "delta_Pforward_lowcoord_sem", "delta_pre_nacc",
            "delta_pre_nacc_sem", "presolvation_evidence",
        ] if c in verdict
    ]
    print(verdict[cols].to_string(index=False, float_format=lambda x: f"{x:.5f}"))

    data = {
        "population": population,
        "events": events,
        "by_fate": by_fate,
        "gate_contrasts": gate_contrasts_df,
        "enrichment": enrichment,
        "diagnostics": diagnostics,
    }
    inv = build_invariants(
        data, args.primary_commitment_ps, args.canonical_r_cut_A
    )
    inv.run(verbose=True)
    inv_path = outdir / "stage3_postprocess_invariants.csv"
    inv.to_frame().to_csv(inv_path, index=False)

    input_fingerprints = diagnostics[[
        "system", "event_fingerprint_sha256_all",
        "event_fingerprint_sha256_complete"
    ]].to_dict(orient="records")
    provenance = {
        "stage": STAGE,
        "stage_version": STAGE_VERSION,
        "source_path": str(Path(__file__).resolve()),
        "source_sha256": SOURCE_SHA256,
        "definitions_version": D.__version__,
        "definitions_path": str(Path(D.__file__).resolve()),
        "definitions_sha256": hashlib.sha256(
            Path(D.__file__).read_bytes()).hexdigest(),
        "input_directory": str(indir),
        "primary_commitment_ps": float(args.primary_commitment_ps),
        "canonical_r_cut_A": float(args.canonical_r_cut_A),
        "input_event_fingerprints": input_fingerprints,
        "written_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    (outdir / "stage3_postprocess_provenance.json").write_text(
        json.dumps(provenance, indent=2, sort_keys=True) + "\n"
    )
    print(f"\nSTAGE 3b complete -> {outdir}")


if __name__ == "__main__":
    main()
