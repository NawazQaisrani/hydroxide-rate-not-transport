#!/usr/bin/env python3
"""
P2_pair_diffusion.py
====================

Paper-2 bridge analysis: pair-level structural-diffusion factorization and
quantitative separation of intra-pair and inter-pair transport loss.

This stage is deliberately MODEL-FREE.  It does not build an MSM, choose a
state vector, perform TICA/VAMP, cluster, or impose Markovianity.

Upstream frozen objects
-----------------------
1. Pipeline2 M0 exact pair-boundary rewards:
       results/pipeline2/M0_pair_rewards/canonical/<system>/M0_pair_rewards.csv.gz
       results/pipeline2/M0_pair_rewards/canonical/<system>/M0_direct_blocks.csv

2. Stage7c clock-free pair-transition topology:
       results/tables/stage7_dimer/canonical/stage7c/<system>/
           stage7c_transition_events.csv.gz

Core structural factorization
-----------------------------
Raw-event level (already locked in Stage 1):

    D_str = D0_raw * f_raw
    D0_raw = Gamma_raw * <|dr_raw|^2> / 6

Pair-boundary level (this stage):

    D0_pair = Gamma_pair * <|g_m^str|^2> / 6
    eta_inter = D_str / D0_pair

Define the within-pair coarse-graining factor

    eta_intra = D0_pair / D0_raw

so that, identically,

    D_str = D0_raw * eta_intra * eta_inter
    f_raw = eta_intra * eta_inter.

Interpretation:
- eta_intra quantifies the structural-displacement efficiency retained after
  raw identity changes are grouped into exact pair-to-pair rewards.  It is the
  pair-scale renormalization associated with cancellation inside a pair-boundary
  interval (same-pair rattling plus the outgoing renewal needed to close the
  interval).
- eta_inter quantifies the remaining correlation penalty among successive
  pair rewards.  It contains pair-to-pair network memory over all event lags.

The additive loss budget is

    D0_raw - D_str
      = (D0_raw - D0_pair) + (D0_pair - D_str)
      = DeltaD_intra       + DeltaD_inter.

The concentration-induced suppression is also exactly decomposed in log space:

    ln[D_str(c_lo)/D_str(c_hi)]
      = ln[D0_raw(c_lo)/D0_raw(c_hi)]
      + ln[eta_intra(c_lo)/eta_intra(c_hi)]
      + ln[eta_inter(c_lo)/eta_inter(c_hi)].

Pair-reward memory
------------------
For exact M0 structural rewards g_m,

    G_k = < g_m . g_{m+k} >,
    G_0 = < |g_m|^2 >.

The direct eta_inter = D_str/D0_pair is primary.  Finite-k sums of G_k/G_0
are diagnostics only, just as in the locked raw-jump analysis.

Topology-conditioned nearest-neighbour memory
---------------------------------------------
For a Stage7c triple

    e_{m-1} -> e_m -> e_{m+1},

the transport-relevant adjacent pair-reward dot product is

    g_{m-1} . g_m.

It is classified by the fate of the central pair e_m:
    onward / branch_back / exact_return.

For each fate alpha,

    G1_alpha_contribution
      = P(alpha) * <g_{m-1}.g_m | alpha>.

The three contributions close exactly to the triple-cohort G1.  This gives a
model-free quantitative decomposition of nearest-neighbour inter-pair memory.

Outputs per system
------------------
P2_factorization_blocks.csv
P2_pair_correlations_blocks.csv
P2_fate_memory_blocks.csv
P2_diagnostics.csv
provenance.json

No publication plots are generated before validation and scientific review.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

PROJECT = Path(os.environ.get("KOH_PROJECT_ROOT", ".")).resolve()  # folder holding the KOH results tree
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "koh_events"))
import definitions as D  # noqa: E402

STAGE = "P2_pair_diffusion"
VERSION = "1.0.0"

M0_REWARD_REQUIRED = [
    "episode_id", "system", "c_M", "walker", "entry_block",
    "entry_frame", "reward_end_frame", "reward_complete",
    "complete_region_eligible", "analysis_eligible", "n_raw",
    "residence_ps", "prev_episode_id", "next_episode_id",
    "gstr_x_A", "gstr_y_A", "gstr_z_A", "gstr2_A2",
]

M0_BLOCK_REQUIRED = [
    "system", "c_M", "n_OH", "block", "fit_window",
    "D_str_A2_per_ps", "Gamma_raw_per_OH_ps", "jump_msq_A2",
    "D0_A2_per_ps", "f_eff",
]

TRANS_REQUIRED = [
    "system", "c_M", "walker", "block",
    "prev_episode_id", "current_episode_id", "next_episode_id",
    "pair_fate",
]

FATES = ["onward", "branch_back", "exact_return"]


def sha256(path: Path, chunk: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            b = fh.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def read_required(path: Path, required: List[str], name: str) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(path)
    header = pd.read_csv(path, nrows=0, compression="infer")
    missing = [c for c in required if c not in header.columns]
    if missing:
        raise RuntimeError(f"{name}: missing required columns {missing} in {path}")
    return pd.read_csv(path, usecols=required, compression="infer", low_memory=False)


def load_m0(m0_dir: Path, system: str) -> Tuple[pd.DataFrame, pd.DataFrame, Path, Path]:
    sd = m0_dir / system
    rp = sd / "M0_pair_rewards.csv.gz"
    bp = sd / "M0_direct_blocks.csv"
    rewards = read_required(rp, M0_REWARD_REQUIRED, f"{system} M0 rewards")
    blocks = read_required(bp, M0_BLOCK_REQUIRED, f"{system} M0 direct blocks")

    if rewards.empty or blocks.empty:
        raise RuntimeError(f"{system}: empty M0 input")

    int_cols = [
        "episode_id", "walker", "entry_block", "entry_frame", "reward_end_frame",
        "reward_complete", "complete_region_eligible", "analysis_eligible",
        "n_raw", "prev_episode_id", "next_episode_id",
    ]
    for c in int_cols:
        rewards[c] = pd.to_numeric(rewards[c], errors="raise").astype(np.int64)
    for c in ["c_M", "residence_ps", "gstr_x_A", "gstr_y_A", "gstr_z_A", "gstr2_A2"]:
        rewards[c] = pd.to_numeric(rewards[c], errors="coerce").astype(float)

    for c in ["n_OH", "block"]:
        blocks[c] = pd.to_numeric(blocks[c], errors="raise").astype(np.int64)
    for c in ["c_M", "D_str_A2_per_ps", "Gamma_raw_per_OH_ps", "jump_msq_A2", "D0_A2_per_ps", "f_eff"]:
        blocks[c] = pd.to_numeric(blocks[c], errors="coerce").astype(float)
    blocks["fit_window"] = blocks["fit_window"].astype(str)

    if rewards["episode_id"].duplicated().any():
        raise RuntimeError(f"{system}: duplicate M0 episode_id")

    rewards = rewards.sort_values(["walker", "entry_frame", "episode_id"]).reset_index(drop=True)
    return rewards, blocks, rp, bp


def load_transitions(stage7c_dir: Path, system: str) -> Tuple[pd.DataFrame, Path]:
    p = stage7c_dir / system / "stage7c_transition_events.csv.gz"
    t = read_required(p, TRANS_REQUIRED, f"{system} Stage7c transitions")
    if t.empty:
        raise RuntimeError(f"{system}: empty Stage7c transition table")
    for c in ["walker", "block", "prev_episode_id", "current_episode_id", "next_episode_id"]:
        t[c] = pd.to_numeric(t[c], errors="raise").astype(np.int64)
    t["c_M"] = pd.to_numeric(t["c_M"], errors="coerce").astype(float)
    t["pair_fate"] = t["pair_fate"].astype(str)
    bad = sorted(set(t["pair_fate"]) - set(FATES))
    if bad:
        raise RuntimeError(f"{system}: invalid Stage7c fates {bad}")
    return t, p


def primary_blocks(blocks: pd.DataFrame, prm: D.Params) -> pd.DataFrame:
    label = D.default_window_label(prm)
    x = blocks[blocks["fit_window"].astype(str) == label].copy()
    if x.empty:
        available = sorted(blocks["fit_window"].astype(str).unique())
        raise RuntimeError(f"primary M0 window {label} absent; available {available}")
    return x.sort_values("block").reset_index(drop=True)


def block_reward_sequences(
    rewards: pd.DataFrame,
    valid_blocks: List[int],
    bframes: int,
) -> Dict[Tuple[int, int], List[np.ndarray]]:
    """
    Assign each complete pair reward to the complete 1 ns block in which its
    outgoing pair-renewal event occurs.  Events exactly at a block boundary are
    excluded to match locked Stage-1 event accounting at frame lf==0.

    Returns {(block, walker): [g_0, g_1, ...]} in chronological order.
    """
    valid_set = set(int(b) for b in valid_blocks)
    x = rewards[
        (rewards["reward_complete"].astype(int) == 1)
        & (rewards["complete_region_eligible"].astype(int) == 1)
    ].copy()
    x["reward_block"] = (x["reward_end_frame"].astype(np.int64) // int(bframes)).astype(np.int64)
    x["reward_lf"] = (x["reward_end_frame"].astype(np.int64) % int(bframes)).astype(np.int64)
    x = x[(x["reward_block"].isin(valid_set)) & (x["reward_lf"] != 0)]

    seqs: Dict[Tuple[int, int], List[np.ndarray]] = {}
    for (b, w), g in x.groupby(["reward_block", "walker"], sort=False):
        g = g.sort_values(["reward_end_frame", "episode_id"])
        arr = g[["gstr_x_A", "gstr_y_A", "gstr_z_A"]].to_numpy(dtype=float)
        seqs[(int(b), int(w))] = [v.copy() for v in arr]
    return seqs


def correlation_block_rows(
    system: str,
    c_M: float,
    seqs: Dict[Tuple[int, int], List[np.ndarray]],
    valid_blocks: List[int],
    kmax: int,
) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []
    for b in valid_blocks:
        arrays = []
        for (bb, _w), seq in seqs.items():
            if bb == int(b) and seq:
                arrays.append(np.asarray(seq, dtype=float))
        if not arrays:
            continue

        c0_parts = [np.sum(a * a, axis=1) for a in arrays if len(a)]
        if not c0_parts:
            continue
        c0arr = np.concatenate(c0_parts)
        G0 = float(np.mean(c0arr))

        running = 1.0
        for k in range(0, kmax + 1):
            parts = []
            for a in arrays:
                if k == 0:
                    parts.append(np.sum(a * a, axis=1))
                elif len(a) > k:
                    parts.append(np.sum(a[:-k] * a[k:], axis=1))
            if not parts:
                continue
            v = np.concatenate(parts)
            Gk = float(np.mean(v))
            norm = float(Gk / G0) if G0 > 0 else np.nan
            prev_running = running
            if k > 0 and np.isfinite(norm):
                running += 2.0 * norm
            cesaro = 0.5 * (prev_running + running) if k > 0 else np.nan
            rows.append({
                "system": system,
                "c_M": float(c_M),
                "block": int(b),
                "k": int(k),
                "Gk_A2": Gk,
                "G0_A2": G0,
                "Gk_over_G0": norm,
                "two_Gk_over_G0": (2.0 * norm if k > 0 else np.nan),
                "partial_factor": (running if k > 0 else 1.0),
                "cesaro_factor": cesaro,
                "n_pairs": int(v.size),
            })
    return pd.DataFrame(rows)


def factorization_blocks(
    system: str,
    c_M: float,
    rewards: pd.DataFrame,
    direct: pd.DataFrame,
    seqs: Dict[Tuple[int, int], List[np.ndarray]],
    prm: D.Params,
) -> pd.DataFrame:
    n_oh = int(direct["n_OH"].iloc[0])
    block_ps = float(prm.block_ps)
    valid_blocks = direct["block"].astype(int).tolist()

    # Earlier pair-episode observables are evaluated on the Stage7 same-block
    # eligible cohort only.  They are diagnostics, not the rate estimator used
    # for D0_pair below.
    elig = rewards[
        (rewards["analysis_eligible"].astype(int) == 1)
        & (rewards["reward_complete"].astype(int) == 1)
    ].copy()

    rows = []
    dlookup = direct.set_index("block")
    for b in valid_blocks:
        seq_arrays = [
            np.asarray(seq, dtype=float)
            for (bb, _w), seq in seqs.items()
            if bb == int(b) and seq
        ]
        n_pair = int(sum(len(a) for a in seq_arrays))
        if n_pair == 0:
            raise RuntimeError(f"{system}: block {b} has zero pair rewards")
        sq = np.concatenate([np.sum(a * a, axis=1) for a in seq_arrays])
        G0 = float(np.mean(sq))
        gamma_pair = float(n_pair / (n_oh * block_ps))
        D0_pair = float(gamma_pair * G0 / 6.0)

        r = dlookup.loc[int(b)]
        D0_raw = float(r.D0_A2_per_ps)
        Dstr = float(r.D_str_A2_per_ps)
        gamma_raw = float(r.Gamma_raw_per_OH_ps)
        f_raw = float(r.f_eff)

        eta_intra = D0_pair / D0_raw if D0_raw != 0 else np.nan
        eta_inter = Dstr / D0_pair if D0_pair != 0 else np.nan
        f_product = eta_intra * eta_inter

        total_loss = D0_raw - Dstr
        intra_loss = D0_raw - D0_pair
        inter_loss = D0_pair - Dstr

        ge = elig[elig["entry_block"].astype(int) == int(b)]
        mean_tau = float(ge["residence_ps"].mean()) if len(ge) else np.nan
        mean_nraw = float(ge["n_raw"].mean()) if len(ge) else np.nan

        rows.append({
            "system": system,
            "c_M": float(c_M),
            "block": int(b),
            "n_OH": n_oh,
            "block_ps": block_ps,
            "n_pair_renewals": n_pair,
            "Gamma_pair_per_OH_ps": gamma_pair,
            "G0_pair_A2": G0,
            "D0_pair_A2_per_ps": D0_pair,
            "Gamma_raw_per_OH_ps": gamma_raw,
            "jump_msq_raw_A2": float(r.jump_msq_A2),
            "D0_raw_A2_per_ps": D0_raw,
            "D_str_A2_per_ps": Dstr,
            "f_raw": f_raw,
            "eta_intra": eta_intra,
            "eta_inter": eta_inter,
            "f_product": f_product,
            "multiplicative_closure": f_product - f_raw,
            "DeltaD_total_A2_per_ps": total_loss,
            "DeltaD_intra_A2_per_ps": intra_loss,
            "DeltaD_inter_A2_per_ps": inter_loss,
            "additive_loss_closure_A2_per_ps": (intra_loss + inter_loss) - total_loss,
            "intra_loss_fraction": intra_loss / total_loss if abs(total_loss) > 1e-15 else np.nan,
            "inter_loss_fraction": inter_loss / total_loss if abs(total_loss) > 1e-15 else np.nan,
            "mean_pair_residence_ps_sameblock": mean_tau,
            "inv_mean_pair_residence_per_ps": 1.0 / mean_tau if np.isfinite(mean_tau) and mean_tau > 0 else np.nan,
            "mean_n_raw_sameblock": mean_nraw,
            "Gamma_raw_over_mean_nraw": gamma_raw / mean_nraw if np.isfinite(mean_nraw) and mean_nraw > 0 else np.nan,
        })
    return pd.DataFrame(rows)


def fate_memory_blocks(
    system: str,
    c_M: float,
    rewards: pd.DataFrame,
    transitions: pd.DataFrame,
    fact: pd.DataFrame,
) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Decompose g_{m-1}.g_m by the Stage7c fate of central pair e_m."""
    lookup = rewards.set_index("episode_id", drop=False)
    fact_g0 = fact.set_index("block")["G0_pair_A2"].to_dict()

    rows = []
    missing_episode = 0
    bad_chain = 0
    working = []

    for tr in transitions.itertuples(index=False):
        p = int(tr.prev_episode_id)
        m = int(tr.current_episode_id)
        n = int(tr.next_episode_id)
        if p not in lookup.index or m not in lookup.index or n not in lookup.index:
            missing_episode += 1
            continue
        rp = lookup.loc[p]
        rm = lookup.loc[m]

        if int(rp.next_episode_id) != m or int(rm.next_episode_id) != n:
            bad_chain += 1
            continue
        if int(rp.reward_complete) != 1 or int(rm.reward_complete) != 1:
            bad_chain += 1
            continue

        gp = rp[["gstr_x_A", "gstr_y_A", "gstr_z_A"]].to_numpy(dtype=float)
        gm = rm[["gstr_x_A", "gstr_y_A", "gstr_z_A"]].to_numpy(dtype=float)
        dot = float(np.dot(gp, gm))
        np_ = float(np.linalg.norm(gp))
        nm_ = float(np.linalg.norm(gm))
        cos = dot / (np_ * nm_) if np_ > 1e-15 and nm_ > 1e-15 else np.nan
        working.append({
            "block": int(tr.block),
            "fate": str(tr.pair_fate),
            "dot_A2": dot,
            "cos": cos,
        })

    wdf = pd.DataFrame(working)
    if wdf.empty:
        raise RuntimeError(f"{system}: no matched Stage7c triple rewards")

    for b, g in wdf.groupby("block", sort=True):
        G0 = float(fact_g0.get(int(b), np.nan))
        n = len(g)
        G1triple = float(g["dot_A2"].mean())
        recs = []
        for fate in FATES:
            h = g[g["fate"] == fate]
            nf = len(h)
            P = nf / n
            mu = float(h["dot_A2"].mean()) if nf else np.nan
            mc = float(h["cos"].mean()) if nf else np.nan
            contrib = P * mu if nf else 0.0
            recs.append((fate, nf, P, mu, mc, contrib))

        closure = sum(r[-1] for r in recs) - G1triple
        pclose = sum(r[2] for r in recs) - 1.0
        for fate, nf, P, mu, mc, contrib in recs:
            rows.append({
                "system": system,
                "c_M": float(c_M),
                "block": int(b),
                "fate": fate,
                "n_triples_block": int(n),
                "n_fate": int(nf),
                "P_fate": float(P),
                "mean_dot_A2": mu,
                "mean_cos": mc,
                "G1_contribution_A2": float(contrib),
                "G1_contribution_over_G0": float(contrib / G0) if np.isfinite(G0) and G0 > 0 else np.nan,
                "G1_triple_A2": G1triple,
                "G1_triple_over_G0": float(G1triple / G0) if np.isfinite(G0) and G0 > 0 else np.nan,
                "contribution_closure_A2": float(closure),
                "probability_closure": float(pclose),
            })

    return pd.DataFrame(rows), {
        "missing_transition_episode_ids": int(missing_episode),
        "bad_transition_reward_chain": int(bad_chain),
    }


def internal_diagnostics(
    system: str,
    rewards: pd.DataFrame,
    fact: pd.DataFrame,
    corr: pd.DataFrame,
    fate: pd.DataFrame,
    fate_diag: Dict[str, int],
) -> Dict[str, object]:
    g = rewards[["gstr_x_A", "gstr_y_A", "gstr_z_A"]].to_numpy(dtype=float)
    g2 = np.sum(g * g, axis=1)
    stored = rewards["gstr2_A2"].to_numpy(dtype=float)
    max_g2_diff = float(np.nanmax(np.abs(g2 - stored)))

    max_mult = float(np.nanmax(np.abs(fact["multiplicative_closure"].to_numpy(dtype=float))))
    max_add = float(np.nanmax(np.abs(fact["additive_loss_closure_A2_per_ps"].to_numpy(dtype=float))))

    # C0 must be the G0 used in the factorization for every block represented.
    c0 = corr[corr["k"].astype(int) == 0][["block", "G0_A2"]]
    chk = fact[["block", "G0_pair_A2"]].merge(c0, on="block", how="inner")
    max_c0 = float(np.nanmax(np.abs(chk["G0_pair_A2"] - chk["G0_A2"]))) if len(chk) else np.inf

    max_fate_close = float(np.nanmax(np.abs(fate["contribution_closure_A2"].to_numpy(dtype=float))))
    max_pclose = float(np.nanmax(np.abs(fate["probability_closure"].to_numpy(dtype=float))))

    failed = []
    if max_g2_diff > 1e-10:
        failed.append("gstr2_vector_closure")
    if max_mult > 5e-12:
        failed.append("multiplicative_factorization_closure")
    if max_add > 5e-12:
        failed.append("additive_loss_closure")
    if max_c0 > 1e-10:
        failed.append("G0_correlation_factorization_match")
    if max_fate_close > 1e-10:
        failed.append("fate_G1_contribution_closure")
    if max_pclose > 1e-12:
        failed.append("fate_probability_closure")
    if fate_diag["missing_transition_episode_ids"] != 0:
        failed.append("missing_transition_episode_ids")
    if fate_diag["bad_transition_reward_chain"] != 0:
        failed.append("bad_transition_reward_chain")

    return {
        "system": system,
        "P2_version": VERSION,
        "status": "PASS" if not failed else "FAIL",
        "failed_checks": ";".join(failed),
        "n_rewards_total": int(len(rewards)),
        "n_factorization_blocks": int(len(fact)),
        "n_correlation_rows": int(len(corr)),
        "n_fate_rows": int(len(fate)),
        "max_gstr2_vector_diff_A2": max_g2_diff,
        "max_multiplicative_closure": max_mult,
        "max_additive_loss_closure_A2_per_ps": max_add,
        "max_G0_match_A2": max_c0,
        "max_fate_G1_contribution_closure_A2": max_fate_close,
        "max_fate_probability_closure": max_pclose,
        **fate_diag,
    }


def analyse_system(
    system: str,
    m0_dir: Path,
    stage7c_dir: Path,
    outbase: Path,
    prm: D.Params,
    kmax: int,
) -> None:
    rewards, blocks, reward_path, block_path = load_m0(m0_dir, system)
    transitions, trans_path = load_transitions(stage7c_dir, system)
    direct = primary_blocks(blocks, prm)

    c_M = float(direct["c_M"].iloc[0])
    if not np.allclose(rewards["c_M"].dropna().to_numpy(float), c_M, atol=1e-12):
        raise RuntimeError(f"{system}: concentration mismatch in M0 rewards")
    if not np.allclose(transitions["c_M"].dropna().to_numpy(float), c_M, atol=1e-12):
        raise RuntimeError(f"{system}: concentration mismatch in Stage7c transitions")

    bframes = D.block_frames(prm.block_ps, prm.saved_dt_fs)
    valid_blocks = direct["block"].astype(int).tolist()
    seqs = block_reward_sequences(rewards, valid_blocks, bframes)
    corr = correlation_block_rows(system, c_M, seqs, valid_blocks, kmax)
    fact = factorization_blocks(system, c_M, rewards, direct, seqs, prm)
    fate, fate_diag = fate_memory_blocks(system, c_M, rewards, transitions, fact)
    diag = internal_diagnostics(system, rewards, fact, corr, fate, fate_diag)
    if diag["status"] != "PASS":
        raise RuntimeError(f"{system}: P2 internal validation failed: {diag['failed_checks']}")

    sd = outbase / "canonical" / system
    sd.mkdir(parents=True, exist_ok=True)
    fact.to_csv(sd / "P2_factorization_blocks.csv", index=False)
    corr.to_csv(sd / "P2_pair_correlations_blocks.csv", index=False)
    fate.to_csv(sd / "P2_fate_memory_blocks.csv", index=False)
    pd.DataFrame([diag]).to_csv(sd / "P2_diagnostics.csv", index=False)

    D.write_provenance(
        sd, STAGE, prm,
        {
            "P2_version": VERSION,
            "system": system,
            "M0_rewards": str(reward_path),
            "M0_direct_blocks": str(block_path),
            "Stage7c_transition_events": str(trans_path),
            "M0_rewards_sha256": sha256(reward_path),
            "M0_direct_blocks_sha256": sha256(block_path),
            "Stage7c_transition_events_sha256": sha256(trans_path),
            "kmax": int(kmax),
            "primary_direct_inter_factor": "eta_inter = D_str / D0_pair",
            "intra_factor": "eta_intra = D0_pair / D0_raw",
            "exact_identity": "f_raw = eta_intra * eta_inter",
            "fate_conditioned_pair": "g_(m-1) dot g_m conditioned on fate of e_m",
        },
    )

    print("=" * 92)
    print(f"P2 PAIR DIFFUSION | {system} | c={c_M:g} M")
    print(f"  blocks                 : {len(fact)}")
    print(f"  pair correlation kmax  : {kmax}")
    print(f"  Stage7c triples         : {transitions.shape[0]:,}")
    print(f"  validation              : {diag['status']}")
    print(f"  output                  : {sd}")


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Pair-level diffusion factorization for transfer-pair paper.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument(
        "--m0-dir", type=Path,
        default=PROJECT / "results" / "pipeline2" / "M0_pair_rewards" / "canonical",
    )
    ap.add_argument(
        "--stage7c-dir", type=Path,
        default=PROJECT / "results" / "tables" / "stage7_dimer" / "canonical" / "stage7c",
    )
    ap.add_argument(
        "--outdir", type=Path,
        default=PROJECT / "results" / "pipeline2" / "P2_pair_diffusion",
    )
    ap.add_argument("--systems", nargs="+", default=D.SYSTEM_ORDER)
    ap.add_argument("--kmax", type=int, default=30)
    args = ap.parse_args()

    prm = D.Params()
    prm.validate()
    if not prm.is_canonical():
        raise RuntimeError("P2 requires canonical locked Stage-0 parameters")
    if args.kmax < 1:
        raise SystemExit("--kmax must be >=1")

    outbase = args.outdir.resolve()
    for system in args.systems:
        analyse_system(
            system,
            args.m0_dir.resolve(),
            args.stage7c_dir.resolve(),
            outbase,
            prm,
            int(args.kmax),
        )

    D.write_provenance(
        outbase / "canonical", STAGE, prm,
        {
            "P2_version": VERSION,
            "systems": list(args.systems),
            "kmax": int(args.kmax),
            "m0_dir": str(args.m0_dir.resolve()),
            "stage7c_dir": str(args.stage7c_dir.resolve()),
        },
    )
    print(f"\nP2 calculator complete -> {outbase / 'canonical'}")


if __name__ == "__main__":
    main()
