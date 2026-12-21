#!/usr/bin/env python3
"""Block-first postprocessing for the Paper-2 memory-mechanism stage."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Iterable, List

import numpy as np
import pandas as pd

from P2M_memory_mechanism import D, FATES, STAGE, VERSION


def mean_sem(values: Iterable[float]) -> tuple[float, float, int]:
    x = pd.to_numeric(pd.Series(list(values)), errors="coerce").dropna().to_numpy(float)
    if len(x) == 0:
        return np.nan, np.nan, 0
    return float(np.mean(x)), (float(np.std(x, ddof=1) / np.sqrt(len(x)))
                               if len(x) > 1 else np.nan), int(len(x))


def collect(indir: Path, systems: List[str], filename: str) -> pd.DataFrame:
    parts = []
    for system in systems:
        p = indir / system / filename
        if not p.exists():
            raise FileNotFoundError(p)
        x = pd.read_csv(p)
        if x.empty:
            raise RuntimeError(f"Empty input: {p}")
        parts.append(x)
    return pd.concat(parts, ignore_index=True)


def aggregate_metrics(df: pd.DataFrame, groups: List[str], metrics: List[str],
                      count_columns: List[str] | None = None) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []
    for key, g in df.groupby(groups, sort=False, dropna=False):
        if not isinstance(key, tuple):
            key = (key,)
        rec: Dict[str, object] = dict(zip(groups, key))
        for metric in metrics:
            m, s, n = mean_sem(g[metric])
            rec[f"{metric}_mean"] = m
            rec[f"{metric}_sem"] = s
            rec[f"{metric}_nblocks"] = n
        for col in count_columns or []:
            rec[f"{col}_total"] = int(pd.to_numeric(g[col], errors="coerce").fillna(0).sum())
        rows.append(rec)
    return pd.DataFrame(rows)


def structure_contrasts(blocks: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    idx = ["system", "c_M", "block", "descriptor"]
    p = blocks.pivot_table(index=idx, columns="pair_fate", values="mean", aggfunc="first")
    n = blocks.pivot_table(index=idx, columns="pair_fate", values="n_events", aggfunc="first")
    p = p.reset_index()
    n = n.reset_index()
    pairs = [
        ("exact_return", "branch_back", "exact_return_minus_branch_back"),
        ("exact_return", "onward", "exact_return_minus_onward"),
        ("branch_back", "onward", "branch_back_minus_onward"),
    ]
    rows = []
    for _, r in p.iterrows():
        nrow = n[
            (n["system"] == r["system"]) & (n["block"] == r["block"])
            & (n["descriptor"] == r["descriptor"])
        ].iloc[0]
        for a, b, label in pairs:
            va = r.get(a, np.nan)
            vb = r.get(b, np.nan)
            rows.append({
                "system": r["system"], "c_M": float(r["c_M"]),
                "block": int(r["block"]), "descriptor": r["descriptor"],
                "contrast": label,
                "difference": float(va - vb) if np.isfinite(va) and np.isfinite(vb) else np.nan,
                "n_fate_a": int(nrow.get(a, 0)) if np.isfinite(nrow.get(a, np.nan)) else 0,
                "n_fate_b": int(nrow.get(b, 0)) if np.isfinite(nrow.get(b, np.nan)) else 0,
            })
    block_out = pd.DataFrame(rows)
    summary = aggregate_metrics(
        block_out, ["system", "c_M", "descriptor", "contrast"], ["difference"],
        ["n_fate_a", "n_fate_b"]
    )
    return block_out, summary


def write_read_first(path: Path, null_summary: pd.DataFrame,
                     pathway: pd.DataFrame, contrasts: pd.DataFrame,
                     diagnostics: pd.DataFrame) -> None:
    lines = [
        "P2 MEMORY-MECHANISM ANALYSIS — READ FIRST",
        "=" * 88,
        "Observed and null probabilities are block-first means. The primary H-bond null",
        "is interpretable only where target coverage passes the configured gate.",
        "",
    ]
    hb = null_summary[null_summary["null_model"] == "hbond"]
    for system in D.SYSTEM_ORDER:
        h = hb[hb["system"] == system]
        if h.empty:
            continue
        r = h.iloc[0]
        d = diagnostics[diagnostics["system"] == system].iloc[0]
        lines.extend([
            f"{system:>5s}  c={float(r.c_M):5.2f} M",
            f"  P_ex observed(valid) = {r.P_exact_obs_valid_mean:.6f} +/- {r.P_exact_obs_valid_sem:.6f}",
            f"  P_ex null            = {r.P_exact_null_mean:.6f} +/- {r.P_exact_null_sem:.6f}",
            f"  excess Delta P_ex    = {r.Delta_P_exact_mean:.6f} +/- {r.Delta_P_exact_sem:.6f}",
            f"  enrichment E_ex      = {r.E_exact_mean:.6f} +/- {r.E_exact_sem:.6f}",
            f"  target coverage      = {r.target_coverage_mean:.6f}  [{d.primary_null_status}]",
        ])
        p = pathway[pathway["system"] == system]
        if not p.empty:
            q = p.iloc[0]
            lines.append(
                f"  topology P(on/br/ex) = {q.P_onward_mean:.6f} / "
                f"{q.P_branch_back_mean:.6f} / {q.P_exact_return_mean:.6f}"
            )
        lines.append("")

    lines.extend([
        "PRIMARY STRUCTURAL COMPARISON",
        "Exact return must first be compared with branch-back because both leave through",
        "the entry vertex. See P2M_structure_contrasts.csv for every descriptor and system.",
        "Key descriptors: escape_n_alternatives_hb, escape_defect_nacc_unique,",
        "escape_defect_ndon_unique, escape_entry_vertex_nK_contact,",
        "escape_nK_bridge_entry_previous, delta_defect_nacc_unique, and",
        "delta_entry_vertex_nK_contact.",
        "",
        "Do not interpret this file as a causal model. Review the full blockwise tables,",
        "cutoff sensitivity, candidate coverage, and concentration-resolved contrasts first.",
    ])
    path.write_text("\n".join(lines) + "\n")


def main() -> None:
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser()
    ap.add_argument("--indir", type=Path, required=True)
    ap.add_argument("--systems", nargs="+", default=D.SYSTEM_ORDER)
    ap.add_argument("--descriptor-spec", type=Path,
                    default=here / "P2M_DESCRIPTOR_SPEC_v0.1.csv")
    args = ap.parse_args()
    indir = args.indir.resolve()
    out = indir / "postprocessed"
    out.mkdir(parents=True, exist_ok=True)

    null_b = collect(indir, args.systems, "P2M_null_blocks.csv")
    path_b = collect(indir, args.systems, "P2M_pathway_blocks.csv")
    struct_b = collect(indir, args.systems, "P2M_structure_blocks.csv")
    sens_b = collect(indir, args.systems, "P2M_null_sensitivity_blocks.csv")
    diag = collect(indir, args.systems, "P2M_diagnostics.csv")
    spec = pd.read_csv(args.descriptor_spec)

    null_metrics = [
        "target_coverage", "P_exact_full", "P_exact_obs_valid", "P_exact_null",
        "Delta_P_exact", "E_exact", "P_exact_given_entry_obs",
        "P_exact_given_entry_null", "Delta_P_exact_given_entry",
        "E_exact_given_entry", "mean_n_candidates", "P_previous_eligible",
        "target_coverage_onward", "target_coverage_branch_back",
        "target_coverage_exact_return",
    ]
    null_summary = aggregate_metrics(
        null_b, ["system", "c_M", "null_model"], null_metrics,
        ["n_events_full", "n_events_valid", "n_entry_side_valid",
         "n_onward_full", "n_onward_valid", "n_branch_back_full",
         "n_branch_back_valid", "n_exact_return_full", "n_exact_return_valid"]
    )
    path_summary = aggregate_metrics(
        path_b, ["system", "c_M"],
        ["P_onward", "P_branch_back", "P_exact_return", "P_entry_side",
         "probability_closure"],
        ["n_transition_events", "n_onward", "n_branch_back", "n_exact_return"]
    )
    struct_summary = aggregate_metrics(
        struct_b, ["system", "c_M", "pair_fate", "descriptor"], ["mean"],
        ["n_events"]
    ).merge(spec, on="descriptor", how="left", validate="many_to_one")
    contrast_b, contrast_summary = structure_contrasts(struct_b)
    contrast_summary = contrast_summary.merge(
        spec, on="descriptor", how="left", validate="many_to_one"
    )
    sens_summary = aggregate_metrics(
        sens_b, ["system", "c_M", "oo_cut_A", "angle_cut_deg"],
        ["target_coverage", "P_exact_obs_valid", "P_exact_null", "Delta_P_exact",
         "E_exact", "mean_n_candidates"],
        ["n_events_full", "n_events_valid"]
    )

    for df in [null_summary, path_summary, struct_summary, contrast_summary, sens_summary]:
        if "system" in df:
            df["_order"] = df["system"].map({s: i for i, s in enumerate(D.SYSTEM_ORDER)})
            df.sort_values(["_order"] + [c for c in ["null_model", "descriptor", "contrast",
                                                           "oo_cut_A", "angle_cut_deg"] if c in df],
                           inplace=True)
            df.drop(columns="_order", inplace=True)

    null_summary.to_csv(out / "P2M_null_summary.csv", index=False)
    path_summary.to_csv(out / "P2M_pathway_probabilities.csv", index=False)
    struct_summary.to_csv(out / "P2M_structure_by_pathway.csv", index=False)
    contrast_b.to_csv(out / "P2M_structure_contrast_blocks.csv", index=False)
    contrast_summary.to_csv(out / "P2M_structure_contrasts.csv", index=False)
    sens_summary.to_csv(out / "P2M_null_sensitivity.csv", index=False)
    diag.to_csv(out / "P2M_diagnostics_all.csv", index=False)

    write_read_first(
        out / "P2M_READ_FIRST.txt", null_summary, path_summary,
        contrast_summary, diag
    )
    receipt = {
        "stage": STAGE, "version": VERSION, "systems": list(args.systems),
        "status": "POSTPROCESSED",
        "statistics": "equal-weight means and SEMs over complete 1 ns blocks",
        "outputs": sorted(p.name for p in out.iterdir() if p.is_file()),
    }
    (out / "P2M_POSTPROCESS.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print((out / "P2M_READ_FIRST.txt").read_text())


if __name__ == "__main__":
    main()
