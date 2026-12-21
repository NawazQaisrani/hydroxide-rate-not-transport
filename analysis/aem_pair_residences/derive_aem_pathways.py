#!/usr/bin/env python3
"""Derive AEM pathway statistics directly from pair rewards.

The conditioning convention exactly matches the KOH analysis: for adjacent
pair rewards (m-1, m), condition g_{m-1}.g_m and cos(theta) on the fate of
the current/right pair m.  Only adjacency within the same
segment/walker/epoch/block chain is allowed.
"""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import pandas as pd


LAMBDAS = [50, 20, 15, 12, 10, 5]
FATES = ["onward", "branch_back", "exact_return"]


def sem(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    return np.std(values, ddof=1) / np.sqrt(len(values)) if len(values) > 1 else np.nan


def reward_path(raw_root: Path, lam: int) -> Path:
    run = "full_21ns_v04" if lam == 10 else "production_v041"
    return raw_root / "T350K" / f"lambda{lam}" / run / "AEM_pair_rewards.csv.gz"


def derive_condition(path: Path, lam: int):
    rewards = pd.read_csv(path, compression="gzip")
    required = {
        "episode_id", "segment", "walker", "epoch", "entry_frame", "block",
        "pair_fate", "g_str_x", "g_str_y", "g_str_z", "g_str2_A2",
    }
    missing = required - set(rewards.columns)
    if missing:
        raise RuntimeError(f"lambda={lam}: missing reward columns {sorted(missing)}")
    if rewards.episode_id.duplicated().any():
        raise RuntimeError(f"lambda={lam}: duplicate episode_id values")

    rows = []
    order = ["segment", "walker", "epoch", "block", "entry_frame"]
    grouped = rewards.sort_values(order).groupby(order[:-1], sort=False)
    for (_, _, _, block), group in grouped:
        if len(group) < 2:
            continue
        vectors = group[["g_str_x", "g_str_y", "g_str_z"]].to_numpy(float)
        left, right = vectors[:-1], vectors[1:]
        dot = np.einsum("ij,ij->i", left, right)
        denom = np.linalg.norm(left, axis=1) * np.linalg.norm(right, axis=1)
        cosine = np.divide(dot, denom, out=np.full(len(dot), np.nan), where=denom > 1e-15)
        fates = group.pair_fate.to_numpy(str)[1:]
        for fate, d, c in zip(fates, dot, cosine):
            if fate in FATES:
                rows.append((int(block), fate, float(d), float(c)))

    pairs = pd.DataFrame(rows, columns=["block", "fate", "dot_A2", "cos"])
    if pairs.empty:
        raise RuntimeError(f"lambda={lam}: no classified adjacent reward pairs")
    if pairs["cos"].dropna().abs().max() > 1.0 + 1e-12:
        raise RuntimeError(f"lambda={lam}: cosine outside [-1,1]")

    block_rows = []
    for block, group in pairs.groupby("block", sort=True):
        g0 = rewards.loc[rewards.block == block, "g_str2_A2"].mean()
        n = len(group)
        triple = group.dot_A2.mean()
        block_contrib = 0.0
        for fate in FATES:
            subset = group[group.fate == fate]
            nf = len(subset)
            probability = nf / n
            mean_dot = subset.dot_A2.mean() if nf else np.nan
            mean_cos = subset.cos.mean() if nf else np.nan
            contribution = probability * mean_dot if nf else 0.0
            block_contrib += contribution
            block_rows.append({
                "temperature_K": 350,
                "lambda": lam,
                "block": int(block),
                "fate": fate,
                "n_pairs_block": n,
                "n_fate": nf,
                "P_fate": probability,
                "mean_dot_A2": mean_dot,
                "mean_cos": mean_cos,
                "G1_contribution_A2": contribution,
                "G1_contribution_over_G0": contribution / g0,
                "G1_triple_A2": triple,
                "G1_triple_over_G0": triple / g0,
                "probability_closure": 0.0,
                "contribution_closure_A2": 0.0,
                "G0_A2": g0,
            })
        probability_sum = sum(r["P_fate"] for r in block_rows if r["lambda"] == lam and r["block"] == block)
        for row in block_rows[-3:]:
            row["probability_closure"] = probability_sum - 1.0
            row["contribution_closure_A2"] = block_contrib - triple
    return rewards, pairs, pd.DataFrame(block_rows)


def summarize(blocks):
    rows = []
    for (lam, fate), group in blocks.groupby(["lambda", "fate"], sort=False):
        rows.append({
            "temperature_K": 350,
            "lambda": int(lam),
            "fate": fate,
            "P_fate_mean": group.P_fate.mean(),
            "P_fate_sem": sem(group.P_fate),
            "mean_dot_A2_mean": group.mean_dot_A2.mean(),
            "mean_dot_A2_sem": sem(group.mean_dot_A2),
            "mean_cos_mean": group.mean_cos.mean(),
            "mean_cos_sem": sem(group.mean_cos),
            "G1_contribution_over_G0_mean": group.G1_contribution_over_G0.mean(),
            "G1_contribution_over_G0_sem": sem(group.G1_contribution_over_G0),
            "G1_triple_over_G0_mean": group.G1_triple_over_G0.mean(),
            "G1_triple_over_G0_sem": sem(group.G1_triple_over_G0),
            "n_fate_total": int(group.n_fate.sum()),
            "n_pairs_total": int(group.groupby("block").n_pairs_block.first().sum()),
            "n_blocks": int(group.block.nunique()),
        })
    return pd.DataFrame(rows)


def main():
    parser = ArgumentParser()
    parser.add_argument("--raw-root", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    all_blocks = []
    diagnostics = []
    for lam in LAMBDAS:
        path = reward_path(args.raw_root, lam)
        if not path.is_file():
            raise FileNotFoundError(path)
        rewards, pairs, blocks = derive_condition(path, lam)
        all_blocks.append(blocks)
        diagnostics.append({
            "lambda": lam,
            "n_rewards": len(rewards),
            "n_classified_adjacent_pairs": len(pairs),
            "n_blocks": blocks.block.nunique(),
            "max_abs_cos": pairs["cos"].dropna().abs().max(),
            "max_abs_probability_closure": blocks.probability_closure.abs().max(),
            "max_abs_contribution_closure_A2": blocks.contribution_closure_A2.abs().max(),
        })
    block_table = pd.concat(all_blocks, ignore_index=True)
    summary = summarize(block_table)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    block_table.to_csv(args.output_dir / "AEM_Fig3_eventwise_blocks.csv", index=False)
    summary.to_csv(args.output_dir / "AEM_Fig3_eventwise_summary.csv", index=False)
    pd.DataFrame(diagnostics).to_csv(args.output_dir / "AEM_Fig3_eventwise_validation.csv", index=False)
    print(pd.DataFrame(diagnostics).to_string(index=False))


if __name__ == "__main__":
    main()
