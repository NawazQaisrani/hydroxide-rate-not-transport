#!/usr/bin/env python3
"""
M0b_postprocess.py
==================

Aggregate Pipeline2 M0 outputs and perform the first scientific coarse-graining
diagnostic.

Two transport objects are compared:

1. M0 direct replay
   The exact frame-resolved persistent-walker coordinate reconstructed from the
   locked Stage-4 event schedule and the original oxygen trajectories.
   This MUST reproduce locked Stage 1.

2. Pair-boundary step representation
   A coarse trajectory that is constant while the system resides in one pair
   state and jumps to the exact cumulative coordinate when the next pair state
   is entered.  This contains NO fitted model.  It is the loss-of-resolution
   test for the pair coarse graining itself.

The second comparison is scientific and is NOT a hard M0 invariant.  If it
differs from direct MD at short fit windows, that is information about how much
intra-pair timing matters.

Outputs
-------
postprocessed/M0_direct_transport_summary.csv
postprocessed/M0_direct_vs_stage1.csv
postprocessed/M0_pair_reward_summary.csv
postprocessed/M0_pair_step_msd.csv
postprocessed/M0_pair_step_transport.csv
postprocessed/M0_pair_step_vs_direct.csv
postprocessed/M0_accounting_summary.csv
postprocessed/M0_READ_FIRST.txt
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

PROJECT = Path(os.environ.get("KOH_PROJECT_ROOT", ".")).resolve()  # folder holding the KOH results tree
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "koh_events"))
import definitions as D  # noqa: E402

VERSION = "1.0.0"

VALUE_COLS = [
    "D_tot_A2_per_ps", "D_veh_A2_per_ps", "D_str_A2_per_ps",
    "D_cross_A2_per_ps", "Gamma_raw_per_OH_ps", "jump_msq_A2",
    "D0_A2_per_ps", "f_eff", "fit_R2_tot", "fit_R2_str",
    "exponent_tot", "exponent_veh", "exponent_str",
]

RENAME = {
    "D_tot_A2_per_ps": "D_tot",
    "D_veh_A2_per_ps": "D_veh",
    "D_str_A2_per_ps": "D_str",
    "D_cross_A2_per_ps": "D_cross",
    "Gamma_raw_per_OH_ps": "Gamma_raw",
    "jump_msq_A2": "jsq",
    "D0_A2_per_ps": "D0",
}


def read_parts(indir: Path, filename: str) -> pd.DataFrame:
    parts = []
    for system in D.SYSTEM_ORDER:
        p = indir / system / filename
        if p.exists():
            parts.append(pd.read_csv(p))
    if not parts:
        raise FileNotFoundError(f"No {filename} under {indir}/<system>/")
    return pd.concat(parts, ignore_index=True)


def aggregate_transport(blocks: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (system, window), g in blocks.groupby(["system", "fit_window"], sort=False):
        rec = {
            "system": system,
            "c_M": float(g["c_M"].iloc[0]),
            "n_OH": int(g["n_OH"].iloc[0]),
            "fit_window": str(window),
            "n_blocks": int(g["block"].nunique()),
            "n_transfers_total": int(g["n_transfers"].sum())
            if "n_transfers" in g else 0,
        }
        for col in VALUE_COLS:
            if col not in g:
                continue
            m, s, _n = D.mean_sem_n(g[col].to_numpy(dtype=float))
            name = RENAME.get(col, col)
            rec[f"{name}_mean"] = m
            rec[f"{name}_sem"] = s
        if "D_closure_A2_per_ps" in g:
            rec["max_abs_closure"] = float(
                np.max(np.abs(g["D_closure_A2_per_ps"].to_numpy(dtype=float)))
            )
        rows.append(rec)
    return D.order_by_system(pd.DataFrame(rows))


def load_stage1_compact(stage1_dir: Path) -> pd.DataFrame:
    p = stage1_dir / "postprocessed" / "stage1_compact.csv"
    if not p.exists():
        raise FileNotFoundError(p)
    return pd.read_csv(p)


def compare_direct_to_stage1(
    direct: pd.DataFrame, stage1: pd.DataFrame
) -> pd.DataFrame:
    merged = direct.merge(
        stage1,
        on=["system", "c_M", "fit_window"],
        how="inner",
        suffixes=("_M0", "_S1"),
    )
    rows = []
    names = [
        "D_tot", "D_veh", "D_str", "D_cross",
        "Gamma_raw", "jsq", "D0", "f_eff", "exponent_tot",
    ]
    for _, r in merged.iterrows():
        rec = {
            "system": r["system"],
            "c_M": float(r["c_M"]),
            "fit_window": r["fit_window"],
        }
        for name in names:
            a = r.get(f"{name}_mean_M0", np.nan)
            b = r.get(f"{name}_mean_S1", np.nan)
            rec[f"{name}_M0"] = a
            rec[f"{name}_Stage1"] = b
            rec[f"{name}_absdiff"] = (
                float(a - b) if np.isfinite(a) and np.isfinite(b) else np.nan
            )
            rec[f"{name}_reldiff_percent"] = (
                100.0 * float(a - b) / abs(float(b))
                if np.isfinite(a) and np.isfinite(b) and b != 0 else np.nan
            )
        rows.append(rec)
    return D.order_by_system(pd.DataFrame(rows))


def pair_reward_block_summary(rewards: pd.DataFrame) -> pd.DataFrame:
    """
    Block-first summary uses the original Stage-7 same-block eligibility so that
    one artificial block boundary never truncates tau_pair.
    """
    x = rewards[
        (rewards["analysis_eligible"].astype(int) == 1)
        & (rewards["reward_complete"].astype(int) == 1)
    ].copy()
    x["block"] = x["entry_block"].astype(int)
    x["n_rows_block"] = 1
    cols = [
        "n_raw", "residence_ps", "gstr2_A2", "gveh2_A2", "gtot2_A2",
        "reward_cross_A2", "reward_dt_ps", "reward_n_raw_events",
    ]

    rows = []
    for (system, c_M, block), g in x.groupby(["system", "c_M", "block"], sort=False):
        rec = {
            "system": system,
            "c_M": float(c_M),
            "block": int(block),
            "n_rows_block": int(len(g)),
            "n_pair_rewards": int(len(g)),
        }
        for c in cols:
            rec[c] = float(pd.to_numeric(g[c], errors="coerce").mean())
        rows.append(rec)
    b = pd.DataFrame(rows)
    out = D.across_blocks(
        b, ["system", "c_M"],
        ["n_pair_rewards"] + cols
    )
    return D.order_by_system(out)


def pair_step_block(
    system: str,
    c_M: float,
    n_oh: int,
    rewards: pd.DataFrame,
    n_complete_blocks: int,
    prm: D.Params,
):
    """
    Construct the NO-MODEL pair-boundary step trajectory.

    For each walker, X_pair(t) equals the exact cumulative direct coordinate at
    the most recently entered pair state. It remains constant until the next
    pair is entered. Thus all intra-pair motion is collapsed into the next
    pair-boundary jump.
    """
    dt_ps = prm.saved_dt_fs / 1000.0
    bframes = D.block_frames(prm.block_ps, prm.saved_dt_fs)

    by_walker = {}
    for w, g in rewards.groupby("walker", sort=False):
        g = g.sort_values(["entry_frame", "episode_id"])
        by_walker[int(w)] = {
            "frames": g["entry_frame"].to_numpy(dtype=np.int64),
            "str": g[["start_str_x_A", "start_str_y_A", "start_str_z_A"]].to_numpy(float),
            "veh": g[["start_veh_x_A", "start_veh_y_A", "start_veh_z_A"]].to_numpy(float),
            "tot": g[["start_tot_x_A", "start_tot_y_A", "start_tot_z_A"]].to_numpy(float),
        }

    msd_rows = []
    block_rows = []
    fit_windows = [
        (float(prm.fit_min_ps), float(prm.fit_max_ps)),
        tuple(map(float, D.FIT_WINDOW_ALT)),
    ]

    for block in range(n_complete_blocks):
        f0 = block * bframes
        frames = np.arange(f0, f0 + bframes, dtype=np.int64)

        pos_str = np.zeros((bframes, n_oh, 3), dtype=float)
        pos_veh = np.zeros((bframes, n_oh, 3), dtype=float)
        pos_tot = np.zeros((bframes, n_oh, 3), dtype=float)

        for w in range(n_oh):
            d = by_walker[w]
            ef = d["frames"]
            idx = np.searchsorted(ef, frames, side="right") - 1
            valid = idx >= 0
            if np.any(valid):
                pos_str[valid, w] = d["str"][idx[valid]]
                pos_veh[valid, w] = d["veh"][idx[valid]]
                pos_tot[valid, w] = d["tot"][idx[valid]]

        # Each complete block starts at zero, exactly like Stage 1.
        pos_str -= pos_str[0][None, :, :]
        pos_veh -= pos_veh[0][None, :, :]
        pos_tot -= pos_tot[0][None, :, :]

        rows = []
        for lag_ps in prm.lags_ps:
            lag = int(round(float(lag_ps) / dt_ps))
            if lag < 1 or lag >= bframes:
                continue
            dt_ = pos_tot[lag:] - pos_tot[:-lag]
            dv_ = pos_veh[lag:] - pos_veh[:-lag]
            ds_ = pos_str[lag:] - pos_str[:-lag]
            mt = float(np.mean(np.sum(dt_ * dt_, axis=2)))
            mv = float(np.mean(np.sum(dv_ * dv_, axis=2)))
            ms = float(np.mean(np.sum(ds_ * ds_, axis=2)))
            cx = float(np.mean(2.0 * np.sum(dv_ * ds_, axis=2)))
            rows.append({
                "lag_ps": float(lag_ps),
                "lag_frames": int(lag),
                "msd_tot_A2": mt,
                "msd_veh_A2": mv,
                "msd_str_A2": ms,
                "cross_A2": cx,
                "closure_A2": mt - (mv + ms + cx),
                "n_origins": int((bframes - lag) * n_oh),
            })
        msd = pd.DataFrame(rows)
        for _, r in msd.iterrows():
            msd_rows.append({
                "system": system, "c_M": c_M, "block": block, **r.to_dict()
            })

        for fmin, fmax in fit_windows:
            Dt, _, r2t, npt = D.fit_diffusion(msd, "msd_tot_A2", fmin, fmax)
            Dv, _, r2v, _ = D.fit_diffusion(msd, "msd_veh_A2", fmin, fmax)
            Ds, _, r2s, _ = D.fit_diffusion(msd, "msd_str_A2", fmin, fmax)
            Dc, _, r2c, _ = D.fit_diffusion(msd, "cross_A2", fmin, fmax)
            block_rows.append({
                "system": system,
                "c_M": c_M,
                "n_OH": n_oh,
                "block": block,
                "fit_window": f"{fmin:g}:{fmax:g}",
                "fit_min_ps": fmin,
                "fit_max_ps": fmax,
                "n_fit_points": int(npt),
                "D_tot_A2_per_ps": Dt,
                "D_veh_A2_per_ps": Dv,
                "D_str_A2_per_ps": Ds,
                "D_cross_A2_per_ps": Dc,
                "D_sum_A2_per_ps": Dv + Ds + Dc,
                "D_closure_A2_per_ps": Dt - (Dv + Ds + Dc),
                "fit_R2_tot": r2t,
                "fit_R2_veh": r2v,
                "fit_R2_str": r2s,
                "fit_R2_cross": r2c,
                "exponent_tot": D.diffusive_exponent(
                    msd, fmin, fmax, "msd_tot_A2"
                ),
                "exponent_veh": D.diffusive_exponent(
                    msd, fmin, fmax, "msd_veh_A2"
                ),
                "exponent_str": D.diffusive_exponent(
                    msd, fmin, fmax, "msd_str_A2"
                ),
                "n_frames": int(bframes),
                "block_time_ps": float(bframes * dt_ps),
            })

    return pd.DataFrame(msd_rows), pd.DataFrame(block_rows)


def compare_pair_step(step: pd.DataFrame, direct: pd.DataFrame) -> pd.DataFrame:
    s = aggregate_transport(step)
    d = aggregate_transport(direct)
    x = s.merge(
        d, on=["system", "c_M", "fit_window"],
        suffixes=("_pair_step", "_direct"),
    )
    rows = []
    for _, r in x.iterrows():
        rec = {
            "system": r["system"],
            "c_M": float(r["c_M"]),
            "fit_window": r["fit_window"],
        }
        for q in ["D_tot", "D_veh", "D_str", "D_cross", "exponent_tot"]:
            a = r.get(f"{q}_mean_pair_step", np.nan)
            b = r.get(f"{q}_mean_direct", np.nan)
            rec[f"{q}_pair_step"] = a
            rec[f"{q}_direct"] = b
            rec[f"{q}_difference"] = (
                float(a - b) if np.isfinite(a) and np.isfinite(b) else np.nan
            )
            rec[f"{q}_ratio"] = (
                float(a / b) if np.isfinite(a) and np.isfinite(b) and b != 0
                else np.nan
            )
        rows.append(rec)
    return D.order_by_system(pd.DataFrame(rows))


def write_read_first(
    path: Path,
    direct_vs_s1: pd.DataFrame,
    pair_summary: pd.DataFrame,
    step_vs_direct: pd.DataFrame,
    diagnostics: pd.DataFrame,
):
    lines = [
        "PIPELINE2 M0 — READ FIRST",
        "==========================",
        "",
        "M0 contains NO MSM. It freezes the exact pair-event trajectory and",
        "state-to-state displacement rewards.",
        "",
        "Reward convention:",
        "  pair m is sampled immediately after its entry event;",
        "  g_m = R(post-entry of pair m+1) - R(post-entry of pair m);",
        "  the entry event of m is excluded, the outgoing edge-renewal event is included;",
        "  reward_dt = tau_pair exactly.",
        "",
        "A. INTERNAL ACCOUNTING",
        "----------------------",
    ]
    cols = [
        c for c in [
            "system", "internal_status", "max_stage4_jump_vector_diff_A",
            "max_reward_vector_closure_A", "max_reward_time_diff_ps",
            "max_full_accounting_residual_A",
            "n_reward_complete", "n_complete_region_eligible",
        ] if c in diagnostics.columns
    ]
    lines.append(diagnostics[cols].to_string(index=False))

    lines += [
        "",
        "B. DIRECT M0 REPLAY VERSUS LOCKED STAGE 1",
        "------------------------------------------",
        "These values are a HARD validation target.",
    ]
    show = [
        c for c in [
            "system", "c_M", "fit_window",
            "D_tot_reldiff_percent", "D_veh_reldiff_percent",
            "D_str_reldiff_percent", "Gamma_raw_reldiff_percent",
            "jsq_reldiff_percent", "f_eff_reldiff_percent",
        ] if c in direct_vs_s1.columns
    ]
    lines.append(direct_vs_s1[show].to_string(index=False))

    lines += [
        "",
        "C. PAIR-REWARD SUMMARY",
        "----------------------",
    ]
    pcols = [
        c for c in [
            "system", "c_M", "n_blocks",
            "n_raw_mean", "residence_ps_mean",
            "gstr2_A2_mean", "gveh2_A2_mean", "gtot2_A2_mean",
            "reward_cross_A2_mean",
        ] if c in pair_summary.columns
    ]
    lines.append(pair_summary[pcols].to_string(index=False))

    lines += [
        "",
        "D. NO-MODEL PAIR-BOUNDARY STEP TRAJECTORY",
        "-----------------------------------------",
        "This is a SCIENTIFIC diagnostic, not a hard M0 invariant.",
        "It asks how much long-time transport changes if all motion inside a pair",
        "episode is collapsed to the next pair-entry boundary.",
    ]
    scols = [
        c for c in [
            "system", "c_M", "fit_window",
            "D_tot_ratio", "D_str_ratio", "D_veh_ratio",
            "D_cross_pair_step", "D_cross_direct",
            "exponent_tot_pair_step", "exponent_tot_direct",
        ] if c in step_vs_direct.columns
    ]
    lines.append(step_vs_direct[scols].to_string(index=False))
    lines += [
        "",
        "Interpretation rule before M1:",
        "  direct replay must reproduce Stage 1;",
        "  pair-step deviations are not repaired or tuned in M0;",
        "  they quantify information removed by the transfer-pair coarse graining.",
        "",
    ]
    path.write_text("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser(
        description="Pipeline2 M0b postprocessing.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument(
        "--indir", type=Path,
        default=PROJECT / "results" / "pipeline2" / "M0_pair_rewards" / "canonical",
    )
    ap.add_argument(
        "--stage1-dir", type=Path,
        default=PROJECT / "results" / "tables" / "stage1_transport" / "canonical",
    )
    ap.add_argument("--outdir", type=Path, default=None)
    args = ap.parse_args()

    prm = D.Params()
    indir = args.indir.resolve()
    outdir = (args.outdir or indir / "postprocessed").resolve()
    outdir.mkdir(parents=True, exist_ok=True)

    direct_blocks = read_parts(indir, "M0_direct_blocks.csv")
    rewards = read_parts(indir, "M0_pair_rewards.csv.gz")
    diagnostics = read_parts(indir, "M0_diagnostics.csv")
    stage1 = load_stage1_compact(args.stage1_dir.resolve())

    direct_summary = aggregate_transport(direct_blocks)
    direct_vs_s1 = compare_direct_to_stage1(direct_summary, stage1)
    pair_summary = pair_reward_block_summary(rewards)

    # Build no-model pair-boundary step transport one system at a time.
    step_msd_parts = []
    step_block_parts = []
    for system in D.SYSTEM_ORDER:
        g = rewards[rewards["system"] == system].copy()
        if g.empty:
            continue
        meta = D.system_meta(system)
        drow = diagnostics[diagnostics["system"] == system]
        if drow.empty:
            raise RuntimeError(f"{system}: missing M0 diagnostics")
        nb = int(drow.iloc[0]["n_complete_blocks"])
        msd, blocks = pair_step_block(
            system, float(meta["c_M"]), int(meta["n_OH"]), g, nb, prm
        )
        step_msd_parts.append(msd)
        step_block_parts.append(blocks)

    step_msd = D.order_by_system(pd.concat(step_msd_parts, ignore_index=True))
    step_blocks = D.order_by_system(pd.concat(step_block_parts, ignore_index=True))
    step_summary = aggregate_transport(step_blocks)
    step_vs_direct = compare_pair_step(step_blocks, direct_blocks)

    direct_summary.to_csv(outdir / "M0_direct_transport_summary.csv", index=False)
    direct_vs_s1.to_csv(outdir / "M0_direct_vs_stage1.csv", index=False)
    pair_summary.to_csv(outdir / "M0_pair_reward_summary.csv", index=False)
    step_msd.to_csv(outdir / "M0_pair_step_msd.csv", index=False)
    step_blocks.to_csv(outdir / "M0_pair_step_transport.csv", index=False)
    step_summary.to_csv(outdir / "M0_pair_step_transport_summary.csv", index=False)
    step_vs_direct.to_csv(outdir / "M0_pair_step_vs_direct.csv", index=False)
    diagnostics.to_csv(outdir / "M0_accounting_summary.csv", index=False)

    write_read_first(
        outdir / "M0_READ_FIRST.txt",
        direct_vs_s1, pair_summary, step_vs_direct, diagnostics
    )

    print("#" * 100)
    print("PIPELINE2 M0b — POSTPROCESSING")
    print("#" * 100)
    print(f"output: {outdir}")
    print("\nDIRECT REPLAY vs STAGE 1")
    print(direct_vs_s1.to_string(index=False))
    print("\nPAIR-STEP vs DIRECT")
    print(step_vs_direct.to_string(index=False))


if __name__ == "__main__":
    main()
