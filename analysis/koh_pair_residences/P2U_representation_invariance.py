#!/usr/bin/env python3
"""P2U: test whether the four hydroxide diffusion terms are representation invariant.

The frozen M0 object contains the original identity-tracked coordinates sampled
at every transfer-pair boundary and the exact state-to-state rewards

    g_tot = g_str + g_veh.

This calculator never replaces the vehicular coordinate by a pair midpoint or
centre of mass.  It reconstructs the same physical coordinates by cumulatively
summing M0 rewards, compares that reconstruction with the stored single-defect
coordinate at the same boundaries, and only then estimates diffusion.

Three comparisons are deliberately kept separate:

1. ``single_boundary`` versus ``pair_boundary`` is a strict representation
   identity on the same physical-time samples and must close numerically.
2. ``single_full`` versus ``pair_boundary`` tests whether pair-boundary
   subsampling preserves the locked full-grid diffusion estimate within block
   uncertainty.  A difference here is a sampling result, not a vector-closure
   failure.
3. finite-k reward correlations diagnose where local and delayed memory live.
   They are truncated reconstructions and are not substituted for the direct
   time-domain estimates.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
import pandas as pd

PROJECT = Path(os.environ.get("KOH_PROJECT_ROOT", ".")).resolve()  # folder holding the KOH results tree
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "koh_events"))
import definitions as D  # noqa: E402

STAGE = "P2_representation_invariance"
VERSION = "0.1.0-candidate"

COMPONENTS = ("tot", "str", "veh", "cross")
VEC_COMPONENTS = ("tot", "str", "veh")

REWARD_REQUIRED = [
    "episode_id", "next_episode_id", "system", "c_M", "walker",
    "entry_frame", "reward_end_frame", "reward_complete",
    "complete_region_eligible", "analysis_eligible",
    "start_str_x_A", "start_str_y_A", "start_str_z_A",
    "start_veh_x_A", "start_veh_y_A", "start_veh_z_A",
    "start_tot_x_A", "start_tot_y_A", "start_tot_z_A",
    "end_str_x_A", "end_str_y_A", "end_str_z_A",
    "end_veh_x_A", "end_veh_y_A", "end_veh_z_A",
    "end_tot_x_A", "end_tot_y_A", "end_tot_z_A",
    "gstr_x_A", "gstr_y_A", "gstr_z_A",
    "gveh_x_A", "gveh_y_A", "gveh_z_A",
    "gtot_x_A", "gtot_y_A", "gtot_z_A",
]

DIRECT_REQUIRED = [
    "system", "c_M", "n_OH", "block", "fit_window",
    "fit_min_ps", "fit_max_ps", "D_tot_A2_per_ps",
    "D_str_A2_per_ps", "D_veh_A2_per_ps", "D_cross_A2_per_ps",
    "D_closure_A2_per_ps", "n_frames", "block_time_ps",
]


def sha256(path: Path, chunk: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            b = fh.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def read_required(path: Path, required: Sequence[str], label: str) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(path)
    header = pd.read_csv(path, nrows=0, compression="infer")
    missing = [c for c in required if c not in header.columns]
    if missing:
        raise RuntimeError(f"{label}: missing columns {missing} in {path}")
    return pd.read_csv(
        path, usecols=list(required), compression="infer", low_memory=False
    )


def load_inputs(m0_dir: Path, system: str) -> Tuple[pd.DataFrame, pd.DataFrame, Path, Path]:
    sd = m0_dir / system
    reward_path = sd / "M0_pair_rewards.csv.gz"
    direct_path = sd / "M0_direct_blocks.csv"
    r = read_required(reward_path, REWARD_REQUIRED, f"{system} rewards")
    d = read_required(direct_path, DIRECT_REQUIRED, f"{system} direct blocks")
    if r.empty or d.empty:
        raise RuntimeError(f"{system}: empty M0 input")

    int_cols = [
        "episode_id", "next_episode_id", "walker", "entry_frame",
        "reward_end_frame", "reward_complete", "complete_region_eligible",
        "analysis_eligible",
    ]
    for c in int_cols:
        r[c] = pd.to_numeric(r[c], errors="raise").astype(np.int64)
    r["c_M"] = pd.to_numeric(r["c_M"], errors="raise").astype(float)
    for c in [x for x in REWARD_REQUIRED if x.endswith("_A")]:
        r[c] = pd.to_numeric(r[c], errors="coerce").astype(float)

    for c in ["n_OH", "block", "n_frames"]:
        d[c] = pd.to_numeric(d[c], errors="raise").astype(np.int64)
    for c in [
        "c_M", "fit_min_ps", "fit_max_ps", "D_tot_A2_per_ps",
        "D_str_A2_per_ps", "D_veh_A2_per_ps", "D_cross_A2_per_ps",
        "D_closure_A2_per_ps", "block_time_ps",
    ]:
        d[c] = pd.to_numeric(d[c], errors="coerce").astype(float)
    d["fit_window"] = d["fit_window"].astype(str)

    if r["episode_id"].duplicated().any():
        raise RuntimeError(f"{system}: duplicate episode_id")
    if set(r["system"].astype(str)) != {system} or set(d["system"].astype(str)) != {system}:
        raise RuntimeError(f"{system}: system label mismatch in M0 inputs")
    return (
        r.sort_values(["walker", "entry_frame", "episode_id"]).reset_index(drop=True),
        d.sort_values(["block", "fit_min_ps"]).reset_index(drop=True),
        reward_path,
        direct_path,
    )


def vcols(prefix: str, component: str) -> List[str]:
    return [f"{prefix}_{component}_{axis}_A" for axis in "xyz"]


def reward_cols(component: str) -> List[str]:
    return [f"g{component}_{axis}_A" for axis in "xyz"]


def contiguous_segments(rewards: pd.DataFrame, bframes: int) -> Dict[int, List[pd.DataFrame]]:
    """Return complete, same-block causal reward chains for every block."""
    x = rewards[
        (rewards["reward_complete"] == 1)
        & (rewards["complete_region_eligible"] == 1)
        & (rewards["analysis_eligible"] == 1)
    ].copy()
    x["block"] = (x["entry_frame"] // bframes).astype(int)
    x["end_block"] = (x["reward_end_frame"] // bframes).astype(int)
    x = x[x["block"] == x["end_block"]]

    out: Dict[int, List[pd.DataFrame]] = {}
    for (_walker, block), g in x.groupby(["walker", "block"], sort=False):
        g = g.sort_values(["entry_frame", "episode_id"]).reset_index(drop=True)
        start = 0
        for i in range(len(g) - 1):
            causal = int(g.loc[i, "next_episode_id"]) == int(g.loc[i + 1, "episode_id"])
            time_ok = int(g.loc[i, "reward_end_frame"]) == int(g.loc[i + 1, "entry_frame"])
            if not (causal and time_ok):
                if i + 1 - start > 0:
                    out.setdefault(int(block), []).append(g.iloc[start : i + 1].copy())
                start = i + 1
        if len(g) - start > 0:
            out.setdefault(int(block), []).append(g.iloc[start:].copy())
    return out


def chain_arrays(segment: pd.DataFrame, dt_ps: float) -> Tuple[np.ndarray, Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    """Build stored single-coordinate and reward-reconstructed boundary arrays."""
    n = len(segment)
    times = np.empty(n + 1, dtype=float)
    times[:-1] = segment["entry_frame"].to_numpy(np.int64) * dt_ps
    times[-1] = float(segment.iloc[-1]["reward_end_frame"]) * dt_ps

    single: Dict[str, np.ndarray] = {}
    pair: Dict[str, np.ndarray] = {}
    for comp in VEC_COMPONENTS:
        s = np.empty((n + 1, 3), dtype=float)
        s[:-1] = segment[vcols("start", comp)].to_numpy(float)
        s[-1] = segment.iloc[-1][vcols("end", comp)].to_numpy(float)
        g = segment[reward_cols(comp)].to_numpy(float)
        p = np.empty_like(s)
        p[0] = s[0]
        p[1:] = s[0] + np.cumsum(g, axis=0)
        single[comp] = s
        pair[comp] = p
    return times, single, pair


def nearest_endpoint(times: np.ndarray, i: int, target: float) -> int | None:
    """Nearest later boundary to times[i]+target; never crosses the segment."""
    wanted = times[i] + target
    # Do not turn an unavailable long lag into a systematically shorter one by
    # reusing the terminal boundary of the segment.
    if wanted > times[-1]:
        return None
    j = int(np.searchsorted(times, wanted, side="left"))
    candidates = [q for q in (j - 1, j) if q > i and q < len(times)]
    if not candidates:
        return None
    return min(candidates, key=lambda q: (abs(times[q] - wanted), q))


def boundary_msd(
    system: str,
    c_M: float,
    block: int,
    segments: Sequence[pd.DataFrame],
    dt_ps: float,
    lags_ps: Sequence[float],
) -> Tuple[pd.DataFrame, Dict[str, float]]:
    metric_names = [
        *[f"single_{c}" for c in VEC_COMPONENTS],
        *[f"pair_{c}" for c in VEC_COMPONENTS],
        "single_cross", "pair_cross",
    ]
    acc: Dict[float, Dict[str, float]] = {
        float(lag): {
            "n": 0.0, "sum_actual": 0.0, "sum_error": 0.0,
            "sum_abs_error": 0.0, "max_abs_error": 0.0,
            **{f"sum_{name}": 0.0 for name in metric_names},
        }
        for lag in lags_ps
    }
    max_coord = 0.0
    max_vec_closure = 0.0

    for seg in segments:
        times, single, pair = chain_arrays(seg, dt_ps)
        for comp in VEC_COMPONENTS:
            max_coord = max(max_coord, float(np.max(np.linalg.norm(single[comp] - pair[comp], axis=1))))
        max_vec_closure = max(
            max_vec_closure,
            float(np.max(np.linalg.norm(pair["tot"] - pair["str"] - pair["veh"], axis=1))),
        )
        for lag in lags_ps:
            a = acc[float(lag)]
            for i in range(len(times) - 1):
                j = nearest_endpoint(times, i, float(lag))
                if j is None:
                    continue
                actual = float(times[j] - times[i])
                error = actual - float(lag)
                a["n"] += 1.0
                a["sum_actual"] += actual
                a["sum_error"] += error
                a["sum_abs_error"] += abs(error)
                a["max_abs_error"] = max(a["max_abs_error"], abs(error))
                ds_s = single["str"][j] - single["str"][i]
                dv_s = single["veh"][j] - single["veh"][i]
                ds_p = pair["str"][j] - pair["str"][i]
                dv_p = pair["veh"][j] - pair["veh"][i]
                for comp in VEC_COMPONENTS:
                    d_s = single[comp][j] - single[comp][i]
                    d_p = pair[comp][j] - pair[comp][i]
                    a[f"sum_single_{comp}"] += float(np.dot(d_s, d_s))
                    a[f"sum_pair_{comp}"] += float(np.dot(d_p, d_p))
                a["sum_single_cross"] += float(2.0 * np.dot(dv_s, ds_s))
                a["sum_pair_cross"] += float(2.0 * np.dot(dv_p, ds_p))

    rows: List[Dict[str, object]] = []
    max_msd = 0.0
    max_msd_closure = 0.0
    for lag in lags_ps:
        a = acc[float(lag)]
        n = int(a["n"])
        if n == 0:
            continue
        rec: Dict[str, object] = {
            "system": system,
            "c_M": c_M,
            "block": int(block),
            "target_lag_ps": float(lag),
            "mean_actual_lag_ps": a["sum_actual"] / n,
            "mean_lag_error_ps": a["sum_error"] / n,
            "mean_abs_lag_error_ps": a["sum_abs_error"] / n,
            "max_abs_lag_error_ps": a["max_abs_error"],
            "n_origins": n,
        }
        for rep in ("single", "pair"):
            for comp in COMPONENTS:
                rec[f"{rep}_{comp}_A2"] = a[f"sum_{rep}_{comp}"] / n
            clo = rec[f"{rep}_tot_A2"] - (
                rec[f"{rep}_str_A2"] + rec[f"{rep}_veh_A2"] + rec[f"{rep}_cross_A2"]
            )
            rec[f"{rep}_msd_closure_A2"] = float(clo)
            max_msd_closure = max(max_msd_closure, abs(float(clo)))
        for comp in COMPONENTS:
            delta = float(rec[f"pair_{comp}_A2"] - rec[f"single_{comp}_A2"])
            rec[f"pair_minus_single_{comp}_A2"] = delta
            max_msd = max(max_msd, abs(delta))
        rows.append(rec)
    diag = {
        "max_boundary_coordinate_mismatch_A": max_coord,
        "max_boundary_vector_closure_A": max_vec_closure,
        "max_boundary_msd_mismatch_A2": max_msd,
        "max_boundary_msd_closure_A2": max_msd_closure,
    }
    return pd.DataFrame(rows), diag


def linear_fit(x: np.ndarray, y: np.ndarray) -> Tuple[float, float, float, int]:
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 3 or np.unique(x).size < 3:
        return np.nan, np.nan, np.nan, int(len(x))
    slope, intercept = np.polyfit(x, y, 1)
    resid = y - (slope * x + intercept)
    den = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - float(np.sum(resid * resid)) / den if den > 0 else np.nan
    return float(slope / 6.0), float(intercept), float(r2), int(len(x))


def fit_boundary_block(msd: pd.DataFrame, direct: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []
    for _, ref in direct.iterrows():
        fmin, fmax = float(ref.fit_min_ps), float(ref.fit_max_ps)
        g = msd[(msd["target_lag_ps"] >= fmin) & (msd["target_lag_ps"] <= fmax)].copy()
        rec: Dict[str, object] = {
            "system": str(ref.system), "c_M": float(ref.c_M),
            "n_OH": int(ref.n_OH), "block": int(ref.block),
            "fit_window": str(ref.fit_window), "fit_min_ps": fmin,
            "fit_max_ps": fmax, "n_boundary_fit_points": int(len(g)),
            "n_boundary_origins_fit": int(g["n_origins"].sum()) if len(g) else 0,
        }
        x = g["mean_actual_lag_ps"].to_numpy(float) if len(g) else np.array([])
        for comp in COMPONENTS:
            rec[f"D_single_full_{comp}_A2_per_ps"] = float(ref[f"D_{comp}_A2_per_ps"])
            for rep in ("single_boundary", "pair_boundary"):
                prefix = "single" if rep.startswith("single") else "pair"
                y = g[f"{prefix}_{comp}_A2"].to_numpy(float) if len(g) else np.array([])
                dval, intercept, r2, npt = linear_fit(x, y)
                rec[f"D_{rep}_{comp}_A2_per_ps"] = dval
                rec[f"fit_intercept_{rep}_{comp}_A2"] = intercept
                rec[f"fit_R2_{rep}_{comp}"] = r2
                rec[f"n_fit_{rep}_{comp}"] = npt
        for rep in ("single_full", "single_boundary", "pair_boundary"):
            rec[f"D_closure_{rep}_A2_per_ps"] = rec[f"D_{rep}_tot_A2_per_ps"] - (
                rec[f"D_{rep}_str_A2_per_ps"]
                + rec[f"D_{rep}_veh_A2_per_ps"]
                + rec[f"D_{rep}_cross_A2_per_ps"]
            )
        for comp in COMPONENTS:
            rec[f"D_pair_minus_boundary_single_{comp}_A2_per_ps"] = (
                rec[f"D_pair_boundary_{comp}_A2_per_ps"]
                - rec[f"D_single_boundary_{comp}_A2_per_ps"]
            )
            rec[f"D_pair_minus_full_single_{comp}_A2_per_ps"] = (
                rec[f"D_pair_boundary_{comp}_A2_per_ps"]
                - rec[f"D_single_full_{comp}_A2_per_ps"]
            )
        rows.append(rec)
    return pd.DataFrame(rows)


def correlation_block(
    system: str,
    c_M: float,
    block: int,
    segments: Sequence[pd.DataFrame],
    n_oh: int,
    block_ps: float,
    kmax: int,
) -> pd.DataFrame:
    acc: Dict[int, Dict[str, Dict[str, float]]] = {
        k: {q: {"sum": 0.0, "n": 0.0} for q in ("T", "S", "V", "SV", "VS")}
        for k in range(kmax + 1)
    }
    n_rewards = 0
    for seg in segments:
        s = seg[reward_cols("str")].to_numpy(float)
        v = seg[reward_cols("veh")].to_numpy(float)
        t = seg[reward_cols("tot")].to_numpy(float)
        n_rewards += len(seg)
        for k in range(min(kmax, len(seg) - 1) + 1):
            if k == 0:
                values = {
                    "T": np.sum(t * t, axis=1),
                    "S": np.sum(s * s, axis=1),
                    "V": np.sum(v * v, axis=1),
                }
                h = np.sum(s * v, axis=1)
                values["SV"] = h
                values["VS"] = h
            else:
                values = {
                    "T": np.sum(t[:-k] * t[k:], axis=1),
                    "S": np.sum(s[:-k] * s[k:], axis=1),
                    "V": np.sum(v[:-k] * v[k:], axis=1),
                    "SV": np.sum(s[:-k] * v[k:], axis=1),
                    "VS": np.sum(v[:-k] * s[k:], axis=1),
                }
            for q, z in values.items():
                acc[k][q]["sum"] += float(np.sum(z))
                acc[k][q]["n"] += float(len(z))

    gamma = n_rewards / (float(n_oh) * float(block_ps))
    running = {q: 0.0 for q in ("T", "S", "V", "SV", "VS")}
    zero = {q: np.nan for q in ("T", "S", "V", "SV", "VS")}
    rows: List[Dict[str, object]] = []
    h0 = np.nan
    for k in range(kmax + 1):
        vals: Dict[str, float] = {}
        counts: Dict[str, int] = {}
        for q in acc[k]:
            n_q = int(acc[k][q]["n"])
            if n_q:
                vals[q] = acc[k][q]["sum"] / n_q
                counts[q] = n_q
            else:
                vals[q] = np.nan
                counts[q] = 0
        if k == 0:
            h0 = vals["SV"]
            zero = vals.copy()
            for q in ("T", "S", "V"):
                running[q] = vals[q]
            running["SV"] = vals["SV"]
            running["VS"] = vals["VS"]
        else:
            for q in running:
                if np.isfinite(vals[q]) and np.isfinite(running[q]):
                    running[q] += vals[q]

        d_tot = gamma / 6.0 * (vals["T"] if k == 0 else running["T"] * 2.0 - zero["T"])
        d_str = gamma / 6.0 * (vals["S"] if k == 0 else running["S"] * 2.0 - zero["S"])
        d_veh = gamma / 6.0 * (vals["V"] if k == 0 else running["V"] * 2.0 - zero["V"])
        # Explicit sums avoid ambiguity: H0 once, each ordered delayed term once.
        if k == 0:
            d_cross = gamma / 3.0 * h0
            cross_memory = 0.0
        else:
            delayed = (running["SV"] - h0) + (running["VS"] - h0)
            d_cross = gamma / 3.0 * (h0 + delayed)
            cross_memory = gamma / 3.0 * delayed
        corr_identity = vals["T"] - (
            vals["S"] + vals["V"] + vals["SV"] + vals["VS"]
        ) if all(np.isfinite(vals[q]) for q in vals) else np.nan
        rows.append({
            "system": system, "c_M": c_M, "block": int(block), "k": int(k),
            "n_pair_rewards": int(n_rewards), "n_pairs": counts["T"],
            "Gamma_pair_per_OH_ps": float(gamma),
            "T_k_A2": vals["T"], "S_k_A2": vals["S"], "V_k_A2": vals["V"],
            "H_sv_k_A2": vals["SV"], "H_vs_k_A2": vals["VS"],
            "correlation_vector_identity_A2": corr_identity,
            "D_tot_corr_K_A2_per_ps": d_tot,
            "D_str_corr_K_A2_per_ps": d_str,
            "D_veh_corr_K_A2_per_ps": d_veh,
            "D_cross_corr_K_A2_per_ps": d_cross,
            "D_cross_local_A2_per_ps": gamma / 3.0 * h0,
            "D_cross_memory_K_A2_per_ps": cross_memory,
            "D_corr_closure_A2_per_ps": d_tot - (d_str + d_veh + d_cross),
        })
    return pd.DataFrame(rows)


def analyse_system(
    system: str,
    m0_dir: Path,
    outbase: Path,
    kmax: int,
    lags_ps: Sequence[float],
) -> None:
    rewards, direct, reward_path, direct_path = load_inputs(m0_dir, system)
    c_M = float(direct["c_M"].iloc[0])
    n_oh = int(direct["n_OH"].iloc[0])
    block_ps = float(direct["block_time_ps"].iloc[0])
    dt_ps = D.SAVED_DT_FS / 1000.0
    bframes = D.block_frames(block_ps, D.SAVED_DT_FS)
    segments = contiguous_segments(rewards, bframes)
    valid_blocks = sorted(set(direct["block"].astype(int)))

    missing_blocks = [b for b in valid_blocks if b not in segments]
    if missing_blocks:
        raise RuntimeError(f"{system}: no eligible pair-reward chains in blocks {missing_blocks}")

    reward_vec = rewards[reward_cols("tot")].to_numpy(float) - (
        rewards[reward_cols("str")].to_numpy(float)
        + rewards[reward_cols("veh")].to_numpy(float)
    )
    max_reward_closure = float(np.max(np.linalg.norm(reward_vec, axis=1)))

    msd_parts: List[pd.DataFrame] = []
    fit_parts: List[pd.DataFrame] = []
    corr_parts: List[pd.DataFrame] = []
    block_diags: List[Dict[str, float]] = []
    for block in valid_blocks:
        m, diag = boundary_msd(
            system, c_M, block, segments[block], dt_ps, lags_ps
        )
        msd_parts.append(m)
        db = direct[direct["block"] == block]
        fit_parts.append(fit_boundary_block(m, db))
        corr_parts.append(correlation_block(
            system, c_M, block, segments[block], n_oh, block_ps, kmax
        ))
        block_diags.append(diag)

    msd = pd.concat(msd_parts, ignore_index=True)
    fits = pd.concat(fit_parts, ignore_index=True)
    corr = pd.concat(corr_parts, ignore_index=True)

    max_fit_boundary = float(np.nanmax(np.abs([
        fits[f"D_pair_minus_boundary_single_{c}_A2_per_ps"].to_numpy(float)
        for c in COMPONENTS
    ])))
    max_fit_closure = float(np.nanmax(np.abs([
        fits[f"D_closure_{rep}_A2_per_ps"].to_numpy(float)
        for rep in ("single_full", "single_boundary", "pair_boundary")
    ])))
    max_corr_identity = float(np.nanmax(np.abs(corr["correlation_vector_identity_A2"])))
    max_corr_closure = float(np.nanmax(np.abs(corr["D_corr_closure_A2_per_ps"])))

    diag = {
        "system": system, "c_M": c_M, "n_OH": n_oh,
        "version": VERSION, "n_blocks": len(valid_blocks),
        "n_pair_rewards_input": int(len(rewards)),
        "n_same_block_segments": int(sum(len(v) for v in segments.values())),
        "max_reward_vector_closure_A": max_reward_closure,
        "max_boundary_coordinate_mismatch_A": max(d["max_boundary_coordinate_mismatch_A"] for d in block_diags),
        "max_boundary_vector_closure_A": max(d["max_boundary_vector_closure_A"] for d in block_diags),
        "max_boundary_msd_mismatch_A2": max(d["max_boundary_msd_mismatch_A2"] for d in block_diags),
        "max_boundary_msd_closure_A2": max(d["max_boundary_msd_closure_A2"] for d in block_diags),
        "max_boundary_diffusion_mismatch_A2_per_ps": max_fit_boundary,
        "max_diffusion_closure_A2_per_ps": max_fit_closure,
        "max_correlation_vector_identity_A2": max_corr_identity,
        "max_correlation_diffusion_closure_A2_per_ps": max_corr_closure,
    }
    tolerances = {
        "max_reward_vector_closure_A": 1e-10,
        "max_boundary_coordinate_mismatch_A": 1e-8,
        "max_boundary_vector_closure_A": 1e-8,
        "max_boundary_msd_mismatch_A2": 1e-8,
        "max_boundary_msd_closure_A2": 1e-8,
        "max_boundary_diffusion_mismatch_A2_per_ps": 1e-10,
        "max_diffusion_closure_A2_per_ps": 1e-8,
        "max_correlation_vector_identity_A2": 1e-8,
        "max_correlation_diffusion_closure_A2_per_ps": 1e-8,
    }
    failed = [k for k, tol in tolerances.items() if not np.isfinite(diag[k]) or diag[k] > tol]
    diag["internal_status"] = "PASS" if not failed else "FAIL"
    diag["failed_checks"] = ";".join(failed)
    if failed:
        raise RuntimeError(f"{system}: internal representation checks failed: {failed}")

    sd = outbase / "canonical" / system
    sd.mkdir(parents=True, exist_ok=True)
    msd.to_csv(sd / "P2U_boundary_msd_blocks.csv", index=False)
    fits.to_csv(sd / "P2U_diffusion_blocks.csv", index=False)
    corr.to_csv(sd / "P2U_pair_correlations_blocks.csv.gz", index=False, compression="gzip")
    pd.DataFrame([diag]).to_csv(sd / "P2U_diagnostics.csv", index=False)
    provenance = {
        "stage": STAGE, "version": VERSION, "system": system,
        "model_free": True,
        "reward_file": str(reward_path), "reward_sha256": sha256(reward_path),
        "direct_file": str(direct_path), "direct_sha256": sha256(direct_path),
        "saved_dt_fs": D.SAVED_DT_FS, "block_ps": block_ps,
        "lags_ps": [float(x) for x in lags_ps], "kmax": int(kmax),
        "pair_vehicular_definition": "exact original identity-tracked vehicular coordinate sampled at pair boundaries",
        "boundary_endpoint_rule": "nearest later pair boundary to each fixed physical-time target",
        "finite_k_is_diagnostic_not_asymptotic": True,
    }
    (sd / "provenance.json").write_text(json.dumps(provenance, indent=2, sort_keys=True) + "\n")

    print(
        f"{system:>5s} c={c_M:6.2f} M | blocks={len(valid_blocks):2d} | "
        f"rewards={len(rewards):7d} | boundary closure={max_fit_boundary:.2e} | PASS",
        flush=True,
    )


def parse_lags(text: str | None) -> List[float]:
    if not text:
        return [float(x) for x in D.LAGS_PS]
    vals = sorted(set(float(x) for x in text.split(",") if x.strip()))
    if not vals or vals[0] <= 0:
        raise ValueError("lags must be positive comma-separated values")
    return vals


def main() -> None:
    ap = argparse.ArgumentParser(
        description="P2U exact pair-versus-single diffusion representation test.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument(
        "--m0-dir", type=Path,
        default=PROJECT / "results" / "pipeline2" / "M0_pair_rewards" / "canonical",
    )
    ap.add_argument(
        "--outdir", type=Path,
        default=PROJECT / "results" / "pipeline2" / "P2_representation_invariance",
    )
    ap.add_argument("--systems", nargs="+", default=D.SYSTEM_ORDER)
    ap.add_argument("--kmax", type=int, default=200)
    ap.add_argument("--lags-ps", default=None, help="comma-separated physical-time targets")
    args = ap.parse_args()
    if args.kmax < 1:
        raise SystemExit("--kmax must be >= 1")
    lags = parse_lags(args.lags_ps)
    D.validate_fit_window(D.FIT_WINDOW[0], D.FIT_WINDOW[1], lags, D.BLOCK_PS)
    D.validate_fit_window(D.FIT_WINDOW_ALT[0], D.FIT_WINDOW_ALT[1], lags, D.BLOCK_PS)
    for system in args.systems:
        analyse_system(
            system, args.m0_dir.resolve(), args.outdir.resolve(), args.kmax, lags
        )


if __name__ == "__main__":
    main()
