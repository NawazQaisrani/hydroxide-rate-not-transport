#!/usr/bin/env python3
"""Derive AEM pair-confinement statistics directly from production catalogues."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import pandas as pd


LAMBDAS = [50, 20, 15, 12, 10, 5]


def sem(values):
    values = np.asarray(values, float)
    return np.std(values, ddof=1) / np.sqrt(len(values)) if len(values) > 1 else np.nan


def run_name(lam):
    return "full_21ns_v04" if lam == 10 else "production_v041"


def main():
    parser = ArgumentParser()
    parser.add_argument("--raw-root", required=True, type=Path)
    parser.add_argument("--summary-root", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()

    all_blocks = []
    validation = []
    for lam in LAMBDAS:
        run = run_name(lam)
        raw_dir = args.raw_root / "T350K" / f"lambda{lam}" / run
        summary_dir = args.summary_root / "T350K" / f"lambda{lam}" / run
        rewards = pd.read_csv(raw_dir / "AEM_pair_rewards.csv.gz", compression="gzip")
        factor = pd.read_csv(summary_dir / "AEM_pair_factorization_blocks.csv")
        transport = pd.read_csv(summary_dir / "AEM_transport_blocks.csv")

        required = {"block", "entry_frame", "next_entry_frame", "n_raw_hops", "g_str2_A2"}
        missing = required - set(rewards.columns)
        if missing:
            raise RuntimeError(f"lambda={lam}: missing columns {sorted(missing)}")
        rewards["residence_ps"] = (rewards.next_entry_frame - rewards.entry_frame) * 0.005
        blocks = (
            rewards.groupby("block", as_index=False)
            .agg(
                n_pair_rewards=("episode_id", "size"),
                mean_pair_residence_ps=("residence_ps", "mean"),
                mean_n_raw=("n_raw_hops", "mean"),
                G0_pair_A2=("g_str2_A2", "mean"),
            )
            .merge(factor[["block", "eta_intra"]], on="block", validate="one_to_one")
            .merge(transport[["block", "mean_jump2_A2"]], on="block", validate="one_to_one")
        )
        blocks["N_eff"] = blocks.G0_pair_A2 / blocks.mean_jump2_A2
        blocks["N_eff_over_Nraw"] = blocks.N_eff / blocks.mean_n_raw
        blocks.insert(0, "lambda", lam)
        blocks.insert(0, "temperature_K", 350)
        mismatch = np.max(np.abs(blocks.N_eff_over_Nraw - blocks.eta_intra))
        if mismatch > 5e-3:
            raise RuntimeError(f"lambda={lam}: N_eff/N_raw identity mismatch {mismatch:.3e}")
        if (blocks.mean_pair_residence_ps <= 0).any() or (blocks.mean_n_raw <= 0).any():
            raise RuntimeError(f"lambda={lam}: non-positive confinement measure")
        all_blocks.append(blocks)
        validation.append({
            "lambda": lam,
            "n_rewards": len(rewards),
            "n_blocks": len(blocks),
            "max_abs_Neff_over_Nraw_minus_eta_intra": mismatch,
        })

    blocks = pd.concat(all_blocks, ignore_index=True)
    rows = []
    for lam, group in blocks.groupby("lambda", sort=False):
        rows.append({
            "temperature_K": 350,
            "lambda": int(lam),
            "n_blocks": group.block.nunique(),
            "n_pair_rewards_total": int(group.n_pair_rewards.sum()),
            "mean_pair_residence_ps_mean": group.mean_pair_residence_ps.mean(),
            "mean_pair_residence_ps_sem": sem(group.mean_pair_residence_ps),
            "mean_n_raw_mean": group.mean_n_raw.mean(),
            "mean_n_raw_sem": sem(group.mean_n_raw),
            "N_eff_mean": group.N_eff.mean(),
            "N_eff_sem": sem(group.N_eff),
            "N_eff_over_Nraw_mean": group.N_eff_over_Nraw.mean(),
            "N_eff_over_Nraw_sem": sem(group.N_eff_over_Nraw),
            "eta_intra_mean": group.eta_intra.mean(),
            "eta_intra_sem": sem(group.eta_intra),
        })
    summary = pd.DataFrame(rows)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    blocks.to_csv(args.output_dir / "AEM_Fig4_pair_confinement_blocks.csv", index=False)
    summary.to_csv(args.output_dir / "AEM_Fig4_pair_confinement_summary.csv", index=False)
    pd.DataFrame(validation).to_csv(
        args.output_dir / "AEM_Fig4_pair_confinement_validation.csv", index=False
    )
    print(pd.DataFrame(validation).to_string(index=False))
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
