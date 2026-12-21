#!/usr/bin/env python3
"""Derive exact AEM cross-memory and pathway tables for Figure 5."""

from argparse import ArgumentParser
from pathlib import Path
import numpy as np
import pandas as pd

LAMBDAS = [50, 20, 15, 12, 10, 5]
LAGS = [0, 1, 5, 10, 20, 30]
FATES = ["onward", "branch_back", "exact_return"]
PATHWAYS = ["within_pair", *FATES]


def sem(values):
    values = np.asarray(values, float)
    return np.std(values, ddof=1) / np.sqrt(len(values)) if len(values) > 1 else np.nan


def run_name(lam):
    return "full_21ns_v04" if lam == 10 else "production_v041"


def dot_rows(a, b):
    return np.einsum("ij,ij->i", a, b)


def classified_runs(group):
    group = group.sort_values("entry_frame").copy()
    classified = group.pair_fate.isin(FATES)
    run_id = (~classified).cumsum()
    for _, run in group[classified].groupby(run_id[classified]):
        if len(run):
            yield run


def main():
    parser = ArgumentParser()
    parser.add_argument("--summary-root", required=True, type=Path)
    parser.add_argument("--raw-root", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    block_rows, pathway_rows, diagnostics = [], [], []
    vector_cols = {key: [f"g_{name}_{q}" for q in "xyz"] for key, name in
                   [("v", "veh"), ("a", "internal"), ("g", "terminal")]}

    for lam in LAMBDAS:
        run = run_name(lam)
        directory = args.summary_root / "T350K" / f"lambda{lam}" / run
        factor = pd.read_csv(directory / "AEM_pair_factorization_blocks.csv")
        rewards = pd.read_csv(args.raw_root / "T350K" / f"lambda{lam}" / run / "AEM_pair_rewards.csv.gz")
        for block, raw in rewards.groupby("block"):
            rate_all = float(factor.loc[factor.block == block, "pair_rate_per_defect_ps"].iloc[0])
            n_all = len(raw)
            n_class = int(raw.pair_fate.isin(FATES).sum())
            gamma = rate_all * n_class / n_all
            sums = {key: np.zeros(31) for key in PATHWAYS}
            counts = np.zeros(31, dtype=int)
            for _, sequence in raw.groupby(["segment", "walker", "epoch"], sort=False):
                for seq in classified_runs(sequence):
                    v = seq[vector_cols["v"]].to_numpy(float)
                    a = seq[vector_cols["a"]].to_numpy(float)
                    g = seq[vector_cols["g"]].to_numpy(float)
                    fate = seq.pair_fate.to_numpy()
                    n = len(seq)
                    for k in range(min(30, n - 1) + 1):
                        counts[k] += n - k
                        if k == 0:
                            sums["within_pair"][k] += np.sum(2 * dot_rows(v, a))
                            for f in FATES:
                                sums[f][k] += np.sum(2 * dot_rows(v[fate == f], g[fate == f]))
                        else:
                            sums["within_pair"][k] += np.sum(2 * (dot_rows(v[:-k], a[k:]) + dot_rows(v[k:], a[:-k])))
                            forward = 2 * dot_rows(v[:-k], g[k:])
                            reverse = 2 * dot_rows(v[k:], g[:-k])
                            for f in FATES:
                                sums[f][k] += np.sum(forward[fate[k:] == f]) + np.sum(reverse[fate[:-k] == f])
            if np.any(counts == 0):
                raise RuntimeError(f"lambda={lam}, block={block}: insufficient classified sequences")
            per_lag = {p: gamma * sums[p] / counts / 6.0 for p in PATHWAYS}
            cumulative = {p: np.cumsum(per_lag[p]) for p in PATHWAYS}
            total = sum(cumulative.values())
            for lag in LAGS:
                local = sum(per_lag[p][0] for p in PATHWAYS)
                block_rows.append({"temperature_K": 350, "lambda": lam, "block": int(block), "K": lag,
                                   "Dcross_local": local, "Dcross_memory": total[lag] - local,
                                   "Dcross_cumulative": total[lag]})
            for pathway in PATHWAYS:
                pathway_rows.append({"temperature_K": 350, "lambda": lam, "block": int(block),
                                     "K": 30, "pathway": pathway, "Dcross": cumulative[pathway][30]})
            diagnostics.append({"lambda": lam, "block": int(block), "n_all": n_all,
                                "n_classified": n_class, "classified_fraction": n_class / n_all,
                                "closure_residual": abs(sum(cumulative[p][30] for p in PATHWAYS) - total[30])})

    blocks = pd.DataFrame(block_rows)
    pathways = pd.DataFrame(pathway_rows)
    summary_rows = []
    for (lam, lag), group in blocks.groupby(["lambda", "K"], sort=False):
        row = {"temperature_K": 350, "lambda": int(lam), "K": int(lag), "n_blocks": group.block.nunique()}
        for column in ["Dcross_local", "Dcross_memory", "Dcross_cumulative"]:
            row[f"{column}_mean"] = group[column].mean()
            row[f"{column}_sem"] = sem(group[column])
        summary_rows.append(row)
    pathway_summary_rows = []
    for (lam, pathway), group in pathways.groupby(["lambda", "pathway"], sort=False):
        pathway_summary_rows.append({"temperature_K": 350, "lambda": int(lam), "K": 30,
                                     "pathway": pathway, "n_blocks": group.block.nunique(),
                                     "Dcross_mean": group.Dcross.mean(), "Dcross_sem": sem(group.Dcross)})
    summary = pd.DataFrame(summary_rows)
    pathway_summary = pd.DataFrame(pathway_summary_rows)
    diagnostics = pd.DataFrame(diagnostics)
    closure = diagnostics.closure_residual.max()
    if closure > 1e-12:
        raise RuntimeError(f"pathway closure failed: {closure:.3e}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    blocks.to_csv(args.output_dir / "AEM_Fig5_dcross_memory_blocks.csv", index=False)
    pd.DataFrame(summary).to_csv(args.output_dir / "AEM_Fig5_dcross_memory_summary.csv", index=False)
    pathways.to_csv(args.output_dir / "AEM_Fig5_dcross_pathway_blocks.csv", index=False)
    pathway_summary.to_csv(args.output_dir / "AEM_Fig5_dcross_pathway_summary.csv", index=False)
    diagnostics.to_csv(args.output_dir / "AEM_Fig5_dcross_pathway_diagnostics.csv", index=False)
    print(pd.DataFrame(summary)[pd.DataFrame(summary).K == 30].to_string(index=False))
    print(pathway_summary.to_string(index=False))
    print(f"classified fraction range = {diagnostics.classified_fraction.min():.6f}--{diagnostics.classified_fraction.max():.6f}")
    print(f"maximum exact pathway closure residual = {closure:.3e}")


if __name__ == "__main__":
    main()
