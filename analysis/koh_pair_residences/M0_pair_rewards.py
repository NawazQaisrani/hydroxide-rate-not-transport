#!/usr/bin/env python3
"""
M0_pair_rewards.py
==================

PIPELINE2 / M0 — freeze the transfer-pair trajectory and physical rewards.

M0 introduces NO MSM, clustering, TICA/VAMP projection, or state optimization.
Its job is purely representational:

    1. consume the locked Stage-4 raw-event catalogue;
    2. consume the validated Stage-7 unordered pair episodes;
    3. replay the persistent hydroxide walkers through the original trajectory;
    4. attach exact structural, vehicular, and total displacement rewards to
       every pair-to-pair transition;
    5. verify that the replay reproduces the locked Stage-1 transport analysis.

The reward convention is deliberately state-to-state.

If pair m begins immediately after raw event at frame f_m and pair m+1 begins
immediately after the edge-renewal event at frame f_{m+1}, then

    tau_m = (f_{m+1} - f_m) * dt

and

    g_m^X = R_X(f_{m+1}^+) - R_X(f_m^+),

where X is structural, vehicular, or total.

Thus g_m is the physical displacement accumulated WHILE the system resides in
pair state m and executes the transition into pair state m+1.  The entry event
that created pair m is not counted in g_m; the edge-renewal event that creates
pair m+1 is counted in g_m.  This convention makes reward and residence time
refer to exactly the same physical interval.

For an uncensored pair episode, the number of raw events contained in this
reward interval equals the Stage-7 N_raw:
    internal same-edge events after entry + the outgoing edge-renewal event.

Outputs per system
------------------
M0_pair_rewards.csv.gz
M0_boundary_rewards.csv
M0_direct_msd.csv
M0_direct_blocks.csv
M0_diagnostics.csv
provenance.json

No publication plots are generated in M0.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

# pipeline2/M0_pair_rewards -> pipeline2 -> project root
PROJECT = Path(os.environ.get("KOH_PROJECT_ROOT", ".")).resolve()  # folder holding the KOH results tree
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "koh_events"))
import definitions as D  # noqa: E402

STAGE = "M0_pair_rewards"
VERSION = "1.0.0"

EVENT_COLS = [
    "event_id", "system", "c_M", "frame", "time_ps", "block",
    "complete_block", "walker", "A_old_O", "B_new_O",
    "jump_dx_A", "jump_dy_A", "jump_dz_A", "jump_dr2_A2",
]

EPISODE_COLS = [
    "episode_id", "system", "c_M", "walker",
    "edge_lo", "edge_hi",
    "entry_event_id", "last_event_id",
    "entry_frame", "last_raw_frame",
    "entry_time_ps", "last_raw_time_ps", "entry_block",
    "entry_A", "entry_B", "last_A", "last_B",
    "n_raw", "n_internal_same_edge", "active_span_ps",
    "censored", "analysis_eligible",
    "exit_event_id", "exit_frame", "exit_time_ps", "residence_ps",
    "next_edge_lo", "next_edge_hi", "transition_block",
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


def stage4_event_path(stage4_dir: Path, system: str) -> Path:
    sd = stage4_dir / system
    candidates = [
        sd / "stage4_events.csv.gz",
        sd / f"stage4_events_{system}.csv.gz",
        sd / "stage4_events.csv",
        sd / f"stage4_events_{system}.csv",
    ]
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError(
        f"{system}: Stage-4 event catalogue not found under {sd}"
    )


def stage7_episode_path(stage7_dir: Path, system: str) -> Path:
    p = stage7_dir / system / "stage7_pair_episodes.csv.gz"
    if not p.exists():
        raise FileNotFoundError(p)
    return p


def load_events(path: Path, system: str) -> pd.DataFrame:
    header = pd.read_csv(path, nrows=0, compression="infer")
    missing = [c for c in EVENT_COLS if c not in header.columns]
    if missing:
        raise RuntimeError(f"{system}: Stage-4 catalogue missing {missing}")
    ev = pd.read_csv(
        path, usecols=EVENT_COLS, compression="infer", low_memory=False
    )
    if ev.empty:
        raise RuntimeError(f"{system}: empty Stage-4 event catalogue")

    for c in [
        "event_id", "frame", "block", "complete_block", "walker",
        "A_old_O", "B_new_O",
    ]:
        ev[c] = pd.to_numeric(ev[c], errors="raise").astype(np.int64)
    for c in [
        "c_M", "time_ps", "jump_dx_A", "jump_dy_A", "jump_dz_A",
        "jump_dr2_A2",
    ]:
        ev[c] = pd.to_numeric(ev[c], errors="raise").astype(float)

    if ev["event_id"].duplicated().any():
        raise RuntimeError(f"{system}: duplicate Stage-4 event_id values")
    if ev.duplicated(["frame", "walker"]).any():
        n = int(ev.duplicated(["frame", "walker"]).sum())
        raise RuntimeError(
            f"{system}: {n} duplicate (frame,walker) events; M0 assumes at most "
            "one identity change per walker per saved frame"
        )

    ev = ev.sort_values(["frame", "event_id"]).reset_index(drop=True)
    # Event order along each persistent walker is needed for reward/event-count
    # closure. It is independent of global interleaving of different walkers.
    ev["walker_event_index"] = (
        ev.groupby("walker", sort=False).cumcount().astype(np.int64)
    )
    ev["edge_lo"] = np.minimum(ev["A_old_O"], ev["B_new_O"]).astype(np.int64)
    ev["edge_hi"] = np.maximum(ev["A_old_O"], ev["B_new_O"]).astype(np.int64)
    return ev


def load_episodes(path: Path, system: str) -> pd.DataFrame:
    header = pd.read_csv(path, nrows=0, compression="infer")
    missing = [c for c in EPISODE_COLS if c not in header.columns]
    if missing:
        raise RuntimeError(f"{system}: Stage-7 pair catalogue missing {missing}")

    ep = pd.read_csv(
        path, usecols=EPISODE_COLS, compression="infer", low_memory=False
    )
    if ep.empty:
        raise RuntimeError(f"{system}: empty Stage-7 pair catalogue")

    int_cols = [
        "episode_id", "walker", "edge_lo", "edge_hi",
        "entry_event_id", "last_event_id", "entry_frame", "last_raw_frame",
        "entry_block", "entry_A", "entry_B", "last_A", "last_B",
        "n_raw", "n_internal_same_edge", "censored", "analysis_eligible",
        "exit_event_id", "exit_frame", "next_edge_lo", "next_edge_hi",
        "transition_block",
    ]
    for c in int_cols:
        ep[c] = pd.to_numeric(ep[c], errors="raise").astype(np.int64)
    for c in [
        "c_M", "entry_time_ps", "last_raw_time_ps", "active_span_ps",
        "exit_time_ps", "residence_ps",
    ]:
        ep[c] = pd.to_numeric(ep[c], errors="coerce")

    if ep["episode_id"].duplicated().any():
        raise RuntimeError(f"{system}: duplicate Stage-7 episode_id values")
    ep = ep.sort_values(["walker", "entry_frame", "episode_id"]).reset_index(drop=True)
    return ep


def jump_stats(block_jumps: List[List[np.ndarray]], kmax: int):
    """Same block-local estimator used in locked Stage 1."""
    acc = {k: [] for k in range(kmax + 1)}
    for seq in block_jumps:
        if not seq:
            continue
        v = np.asarray(seq, dtype=float)
        acc[0].append(np.sum(v * v, axis=1))
        for k in range(1, kmax + 1):
            if len(v) > k:
                acc[k].append(np.sum(v[:-k] * v[k:], axis=1))
    if not acc[0]:
        return np.nan, {}
    c0arr = np.concatenate(acc[0])
    C0 = float(c0arr.mean())
    out = {}
    for k in range(kmax + 1):
        if acc[k]:
            a = np.concatenate(acc[k])
            out[k] = {
                "Ck": float(a.mean()),
                "Ck_over_C0": float(a.mean() / C0) if C0 else np.nan,
                "n_pairs": int(a.size),
            }
    return C0, out


def validate_stage7_against_events(
    events: pd.DataFrame, episodes: pd.DataFrame, dt_ps: float
) -> Dict[str, float]:
    """Independent, non-reconstructive consistency audit of Stage-7 episodes."""
    by_id = events.set_index("event_id", drop=False)
    bad_entry = bad_last = bad_run_edge = bad_exit = bad_res = 0
    max_res_diff = 0.0
    sum_n_raw = 0

    walker_events = {
        int(w): g.sort_values("walker_event_index").reset_index(drop=True)
        for w, g in events.groupby("walker", sort=False)
    }
    order_lookup: Dict[Tuple[int, int], int] = {}
    for w, g in walker_events.items():
        for j, eid in enumerate(g["event_id"].astype(int)):
            order_lookup[(w, int(eid))] = int(j)

    for r in episodes.itertuples(index=False):
        w = int(r.walker)
        entry = int(r.entry_event_id)
        last = int(r.last_event_id)
        sum_n_raw += int(r.n_raw)

        if entry not in by_id.index:
            bad_entry += 1
            continue
        e0 = by_id.loc[entry]
        if (
            int(e0.walker) != w
            or int(e0.frame) != int(r.entry_frame)
            or min(int(e0.A_old_O), int(e0.B_new_O)) != int(r.edge_lo)
            or max(int(e0.A_old_O), int(e0.B_new_O)) != int(r.edge_hi)
        ):
            bad_entry += 1

        if last not in by_id.index:
            bad_last += 1
            continue
        e1 = by_id.loc[last]
        if int(e1.walker) != w or int(e1.frame) != int(r.last_raw_frame):
            bad_last += 1

        g = walker_events[w]
        i0 = order_lookup[(w, entry)]
        i1 = order_lookup[(w, last)]
        if i1 < i0 or (i1 - i0 + 1) != int(r.n_raw):
            bad_last += 1
        else:
            run = g.iloc[i0:i1 + 1]
            if not np.all(
                (run["edge_lo"].to_numpy(dtype=int) == int(r.edge_lo))
                & (run["edge_hi"].to_numpy(dtype=int) == int(r.edge_hi))
            ):
                bad_run_edge += 1

        if int(r.censored) == 0:
            iexit = i1 + 1
            if iexit >= len(g):
                bad_exit += 1
            else:
                ex = g.iloc[iexit]
                if (
                    int(ex.event_id) != int(r.exit_event_id)
                    or int(ex.frame) != int(r.exit_frame)
                ):
                    bad_exit += 1
                if (
                    int(ex.edge_lo) == int(r.edge_lo)
                    and int(ex.edge_hi) == int(r.edge_hi)
                ):
                    bad_exit += 1
                d = abs(
                    (int(r.exit_frame) - int(r.entry_frame)) * dt_ps
                    - float(r.residence_ps)
                )
                max_res_diff = max(max_res_diff, d)
                if d > 1e-10:
                    bad_res += 1
        else:
            if i1 != len(g) - 1:
                bad_exit += 1

    return {
        "stage7_bad_entry": bad_entry,
        "stage7_bad_last": bad_last,
        "stage7_bad_run_edge": bad_run_edge,
        "stage7_bad_exit": bad_exit,
        "stage7_bad_residence": bad_res,
        "stage7_max_residence_diff_ps": max_res_diff,
        "stage7_sum_n_raw": int(sum_n_raw),
        "stage4_n_events": int(len(events)),
        "stage7_event_accounting_ok": int(sum_n_raw == len(events)),
    }


def replay_trajectory(
    system: str,
    xyz: Path,
    events: pd.DataFrame,
    episodes: pd.DataFrame,
    prm: D.Params,
    progress: int,
):
    """
    Replay the global persistent walkers from the locked Stage-4 event schedule.

    The trajectory is used only to recover physical oxygen motion (vehicular
    displacement) and to verify the locked structural jump vectors.
    """
    meta = D.system_meta(system)
    box = float(meta["box"])
    n_oh = int(meta["n_OH"])
    n_atoms = int(meta["n_atoms"])
    c_M = float(meta["c_M"])
    dt_ps = prm.saved_dt_fs / 1000.0
    bframes = D.block_frames(prm.block_ps, prm.saved_dt_fs)

    # Maps Stage-7 entry event -> episode row. Every pair state is sampled
    # immediately after its entry event.
    entry_map: Dict[int, int] = {
        int(eid): int(i)
        for i, eid in enumerate(episodes["entry_event_id"].astype(int).tolist())
    }
    if len(entry_map) != len(episodes):
        raise RuntimeError(f"{system}: non-unique Stage-7 entry events")

    n_ep = len(episodes)
    start_str = np.full((n_ep, 3), np.nan)
    start_veh = np.full((n_ep, 3), np.nan)
    start_tot = np.full((n_ep, 3), np.nan)

    ev_frame = events["frame"].to_numpy(dtype=np.int64)
    ev_id = events["event_id"].to_numpy(dtype=np.int64)
    ev_w = events["walker"].to_numpy(dtype=np.int64)
    ev_A = events["A_old_O"].to_numpy(dtype=np.int64)
    ev_B = events["B_new_O"].to_numpy(dtype=np.int64)
    ev_jump = events[["jump_dx_A", "jump_dy_A", "jump_dz_A"]].to_numpy(dtype=float)

    ptr = 0
    n_ev = len(events)

    O_idx = H_idx = None
    prev_O = None
    walker_site = None
    cum_str = np.zeros((n_oh, 3), dtype=float)
    cum_veh = np.zeros((n_oh, 3), dtype=float)
    cum_tot = np.zeros((n_oh, 3), dtype=float)

    initial_fallback = 0
    old_site_mismatch = 0
    max_jump_diff = 0.0
    event_frame_mismatch = 0

    # Direct replay uses the same complete-block frame convention as Stage 1.
    cur_block = None
    block_origin_str = block_origin_veh = block_origin_tot = None
    b_str = b_veh = b_tot = None
    b_jumps: List[List[np.ndarray]] = []
    b_transfers = 0
    msd_rows: List[Dict[str, object]] = []
    diff_rows: List[Dict[str, object]] = []

    fit_windows = [
        (float(prm.fit_min_ps), float(prm.fit_max_ps)),
        tuple(map(float, D.FIT_WINDOW_ALT)),
    ]

    def finish_block(bid: int):
        nonlocal b_str, b_veh, b_tot, b_jumps, b_transfers
        if b_tot is None:
            return
        rows = []
        for lag_ps in prm.lags_ps:
            lag = int(round(float(lag_ps) / dt_ps))
            if lag < 1 or lag >= bframes:
                continue
            dt_ = b_tot[lag:] - b_tot[:-lag]
            dv_ = b_veh[lag:] - b_veh[:-lag]
            ds_ = b_str[lag:] - b_str[:-lag]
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
                "system": system, "c_M": c_M, "block": int(bid), **r.to_dict()
            })

        jsq, _ = jump_stats(b_jumps, prm.kmax)
        block_ps = bframes * dt_ps
        gamma = b_transfers / (n_oh * block_ps)

        for fmin, fmax in fit_windows:
            Dt, _, r2t, npt = D.fit_diffusion(msd, "msd_tot_A2", fmin, fmax)
            Dv, _, r2v, _ = D.fit_diffusion(msd, "msd_veh_A2", fmin, fmax)
            Ds, _, r2s, _ = D.fit_diffusion(msd, "msd_str_A2", fmin, fmax)
            Dc, _, r2c, _ = D.fit_diffusion(msd, "cross_A2", fmin, fmax)
            D0 = gamma * jsq / 6.0 if np.isfinite(jsq) else np.nan
            diff_rows.append({
                "system": system,
                "c_M": c_M,
                "n_OH": n_oh,
                "block": int(bid),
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
                "n_transfers": int(b_transfers),
                "block_time_ps": float(block_ps),
                "Gamma_raw_per_OH_ps": float(gamma),
                "jump_msq_A2": float(jsq),
                "D0_A2_per_ps": float(D0),
                "f_eff": float(Ds / D0)
                if np.isfinite(D0) and D0 != 0 else np.nan,
            })

    n_frames = 0
    for frame, symbols, coords in D.iter_xyz(xyz, n_atoms, True, None):
        if frame == 0:
            O_idx, H_idx, _K = D.species_indices(symbols)
            Opos = coords[O_idx]
            Hpos = coords[H_idx]
            mask, _owner, _counts, fb = D.assign_hydroxide(
                Opos, Hpos, box, n_oh, prm.oh_switch_r0, prm.oh_switch_a
            )
            initial_fallback = int(bool(fb))
            walker_site = np.sort(np.where(mask)[0]).astype(np.int64)
            if len(walker_site) != n_oh:
                raise RuntimeError(f"{system}: initial hydroxide cardinality failure")
            prev_O = Opos.copy()

            cur_block = 0
            block_origin_str = cum_str.copy()
            block_origin_veh = cum_veh.copy()
            block_origin_tot = cum_tot.copy()
            b_str = np.zeros((bframes, n_oh, 3), dtype=float)
            b_veh = np.zeros((bframes, n_oh, 3), dtype=float)
            b_tot = np.zeros((bframes, n_oh, 3), dtype=float)
            b_jumps = [[] for _ in range(n_oh)]
            b_transfers = 0
            n_frames = 1
            continue

        Opos = coords[O_idx]
        lf = int(frame % bframes)
        bid = int(frame // bframes)

        # A new block starts at the current frame. The previous complete block
        # is finalized BEFORE the cross-boundary interval is absorbed into the
        # new global coordinate.
        if lf == 0 and cur_block is not None:
            finish_block(int(cur_block))

        # Gather all locked raw events at this saved frame.
        frame_event_indices = []
        while ptr < n_ev and int(ev_frame[ptr]) < frame:
            event_frame_mismatch += 1
            ptr += 1
        while ptr < n_ev and int(ev_frame[ptr]) == frame:
            frame_event_indices.append(ptr)
            ptr += 1

        by_walker: Dict[int, int] = {}
        for ii in frame_event_indices:
            w = int(ev_w[ii])
            if w in by_walker:
                raise RuntimeError(f"{system}: two events for walker {w} at frame {frame}")
            by_walker[w] = int(ii)

        # Physical old-carrier translation is evaluated for every walker.
        for w in range(n_oh):
            old = int(walker_site[w])
            dveh = D.mic(Opos[old] - prev_O[old], box)
            dstr = np.zeros(3, dtype=float)

            ii = by_walker.get(w)
            if ii is not None:
                A = int(ev_A[ii])
                B = int(ev_B[ii])
                if A != old:
                    old_site_mismatch += 1
                jv = D.jump_vectors(prev_O, Opos, A, B, box)
                dstr = jv.dstr
                max_jump_diff = max(
                    max_jump_diff,
                    float(np.linalg.norm(dstr - ev_jump[ii]))
                )
                walker_site[w] = B

            cum_veh[w] += dveh
            cum_str[w] += dstr
            cum_tot[w] += dveh + dstr

            # Pair-state coordinate is sampled post-entry event.
            if ii is not None:
                eid = int(ev_id[ii])
                epi = entry_map.get(eid)
                if epi is not None:
                    start_veh[epi] = cum_veh[w]
                    start_str[epi] = cum_str[w]
                    start_tot[epi] = cum_tot[w]

        # Reset the direct block origin AFTER processing the cross-boundary
        # interval. This exactly mimics Stage 1, whose block starts at the
        # current post-frame identity with coordinate zero.
        if lf == 0:
            cur_block = bid
            block_origin_str = cum_str.copy()
            block_origin_veh = cum_veh.copy()
            block_origin_tot = cum_tot.copy()
            b_str = np.empty((bframes, n_oh, 3), dtype=float)
            b_veh = np.empty((bframes, n_oh, 3), dtype=float)
            b_tot = np.empty((bframes, n_oh, 3), dtype=float)
            b_str[0] = 0.0
            b_veh[0] = 0.0
            b_tot[0] = 0.0
            b_jumps = [[] for _ in range(n_oh)]
            b_transfers = 0
        else:
            b_str[lf] = cum_str - block_origin_str
            b_veh[lf] = cum_veh - block_origin_veh
            b_tot[lf] = cum_tot - block_origin_tot
            for ii in frame_event_indices:
                w = int(ev_w[ii])
                # use the independently recomputed jump
                A, B = int(ev_A[ii]), int(ev_B[ii])
                jv = D.jump_vectors(prev_O, Opos, A, B, box)
                b_jumps[w].append(jv.dstr.copy())
                b_transfers += 1

        prev_O = Opos.copy()
        n_frames = frame + 1
        if progress and n_frames % progress == 0:
            print(
                f"    {system}: {n_frames:,} frames | "
                f"{ptr:,}/{n_ev:,} locked events replayed",
                flush=True,
            )

    if n_frames % bframes == 0 and cur_block is not None:
        finish_block(int(cur_block))

    if ptr != n_ev:
        event_frame_mismatch += int(n_ev - ptr)

    missing_start = int(np.sum(~np.isfinite(start_tot).all(axis=1)))

    replay_diag = {
        "n_frames": int(n_frames),
        "n_complete_blocks": int(D.n_complete_blocks(
            n_frames, prm.block_ps, prm.saved_dt_fs
        )),
        "initial_identity_fallback": int(initial_fallback),
        "old_site_mismatch": int(old_site_mismatch),
        "event_frame_mismatch": int(event_frame_mismatch),
        "missing_pair_entry_snapshots": int(missing_start),
        "max_stage4_jump_vector_diff_A": float(max_jump_diff),
        "final_str": cum_str.copy(),
        "final_veh": cum_veh.copy(),
        "final_tot": cum_tot.copy(),
        "final_frame": int(n_frames - 1),
    }

    return (
        start_str, start_veh, start_tot,
        pd.DataFrame(msd_rows), pd.DataFrame(diff_rows), replay_diag
    )


def build_rewards(
    system: str,
    events: pd.DataFrame,
    episodes: pd.DataFrame,
    start_str: np.ndarray,
    start_veh: np.ndarray,
    start_tot: np.ndarray,
    replay_diag: Dict[str, object],
    prm: D.Params,
):
    dt_ps = prm.saved_dt_fs / 1000.0
    bframes = D.block_frames(prm.block_ps, prm.saved_dt_fs)
    n_complete = int(replay_diag["n_complete_blocks"])
    complete_end_frame_exclusive = n_complete * bframes

    event_lookup = events.set_index("event_id", drop=False)
    ep_entry_to_row = {
        int(eid): int(i)
        for i, eid in enumerate(episodes["entry_event_id"].astype(int).tolist())
    }
    ep_id_to_row = {
        int(eid): int(i)
        for i, eid in enumerate(episodes["episode_id"].astype(int).tolist())
    }

    # Previous-episode relation is causal history and is therefore frozen in M0.
    prev_ep = np.full(len(episodes), -1, dtype=np.int64)
    episode_index_walker = np.full(len(episodes), -1, dtype=np.int64)
    for w, g in episodes.groupby("walker", sort=False):
        idx = g.sort_values(["entry_frame", "episode_id"]).index.to_numpy(dtype=int)
        episode_index_walker[idx] = np.arange(len(idx), dtype=np.int64)
        if len(idx) > 1:
            prev_ep[idx[1:]] = episodes.loc[idx[:-1], "episode_id"].to_numpy(dtype=int)

    reward_rows: List[Dict[str, object]] = []
    boundary_rows: List[Dict[str, object]] = []

    max_reward_vec_closure = 0.0
    max_reward_time_diff = 0.0
    bad_exit_to_next_episode = 0
    bad_reward_event_count = 0
    bad_incoming_vertex = 0
    max_chain_state_diff = 0.0

    final_str = np.asarray(replay_diag["final_str"], dtype=float)
    final_veh = np.asarray(replay_diag["final_veh"], dtype=float)
    final_tot = np.asarray(replay_diag["final_tot"], dtype=float)
    final_frame = int(replay_diag["final_frame"])

    # Precompute row by episode_id for causal previous-edge information.
    for i, r in episodes.iterrows():
        w = int(r.walker)
        cur_edge = {int(r.edge_lo), int(r.edge_hi)}

        previous_episode_id = int(prev_ep[i])
        prev_edge_lo = prev_edge_hi = -1
        incoming_vertex = -1
        opposite_vertex = int(r.entry_B)

        if previous_episode_id >= 0:
            pi = ep_id_to_row[previous_episode_id]
            pr = episodes.iloc[pi]
            prev_edge_lo, prev_edge_hi = int(pr.edge_lo), int(pr.edge_hi)
            shared = cur_edge.intersection({prev_edge_lo, prev_edge_hi})
            if len(shared) != 1:
                bad_incoming_vertex += 1
            else:
                incoming_vertex = int(next(iter(shared)))
                if incoming_vertex != int(r.entry_A):
                    bad_incoming_vertex += 1
                other = list(cur_edge - {incoming_vertex})
                if len(other) == 1:
                    opposite_vertex = int(other[0])

        s_str = start_str[i].copy()
        s_veh = start_veh[i].copy()
        s_tot = start_tot[i].copy()

        if int(r.censored) == 0:
            exit_eid = int(r.exit_event_id)
            j = ep_entry_to_row.get(exit_eid)
            if j is None:
                bad_exit_to_next_episode += 1
                e_str = e_veh = e_tot = np.full(3, np.nan)
                end_frame = int(r.exit_frame)
                next_episode_id = -1
            else:
                if int(episodes.iloc[j].walker) != w:
                    bad_exit_to_next_episode += 1
                e_str = start_str[j].copy()
                e_veh = start_veh[j].copy()
                e_tot = start_tot[j].copy()
                end_frame = int(episodes.iloc[j].entry_frame)
                next_episode_id = int(episodes.iloc[j].episode_id)
                max_chain_state_diff = max(
                    max_chain_state_diff,
                    float(np.linalg.norm(e_tot - start_tot[j]))
                )
            reward_complete = 1
        else:
            e_str = final_str[w].copy()
            e_veh = final_veh[w].copy()
            e_tot = final_tot[w].copy()
            end_frame = final_frame
            next_episode_id = -1
            reward_complete = 0

        gstr = e_str - s_str
        gveh = e_veh - s_veh
        gtot = e_tot - s_tot
        closure = gtot - (gstr + gveh)
        max_reward_vec_closure = max(
            max_reward_vec_closure,
            float(np.linalg.norm(closure))
        )

        reward_dt_ps = (end_frame - int(r.entry_frame)) * dt_ps
        if reward_complete:
            max_reward_time_diff = max(
                max_reward_time_diff,
                abs(reward_dt_ps - float(r.residence_ps))
            )

        # Reward interval event count:
        #   uncensored: events AFTER entry through and including outgoing renewal
        #   censored  : events AFTER entry through the final observed same-edge event
        e0 = event_lookup.loc[int(r.entry_event_id)]
        start_order = int(e0.walker_event_index)
        if reward_complete:
            ex = event_lookup.loc[int(r.exit_event_id)]
            end_order = int(ex.walker_event_index)
            n_reward_events = end_order - start_order
            if n_reward_events != int(r.n_raw):
                bad_reward_event_count += 1
        else:
            # Last Stage-7 event of a censored episode is included in the episode
            # itself, but the reward begins AFTER the entry event.
            last = event_lookup.loc[int(r.last_event_id)]
            end_order = int(last.walker_event_index)
            n_reward_events = max(end_order - start_order, 0)
            if n_reward_events != max(int(r.n_raw) - 1, 0):
                bad_reward_event_count += 1

        cross_reward = float(2.0 * np.dot(gveh, gstr))

        rec = {
            **{c: r[c] for c in EPISODE_COLS if c in r.index},
            "episode_index_walker": int(episode_index_walker[i]),
            "prev_episode_id": int(previous_episode_id),
            "prev_edge_lo": int(prev_edge_lo),
            "prev_edge_hi": int(prev_edge_hi),
            "incoming_vertex": int(incoming_vertex),
            "opposite_vertex": int(opposite_vertex),
            "next_episode_id": int(next_episode_id),
            "reward_complete": int(reward_complete),
            "reward_start_frame": int(r.entry_frame),
            "reward_end_frame": int(end_frame),
            "reward_dt_ps": float(reward_dt_ps),
            "reward_n_raw_events": int(n_reward_events),
            "crosses_block": int(
                reward_complete and
                int(r.entry_frame // bframes) != int(end_frame // bframes)
            ),
            "complete_region_eligible": int(
                reward_complete
                and int(r.entry_frame) < complete_end_frame_exclusive
                and int(end_frame) < complete_end_frame_exclusive
            ),
            "history_eligible": int(
                reward_complete
                and previous_episode_id >= 0
                and int(r.entry_frame) < complete_end_frame_exclusive
                and int(end_frame) < complete_end_frame_exclusive
            ),
            "start_str_x_A": float(s_str[0]),
            "start_str_y_A": float(s_str[1]),
            "start_str_z_A": float(s_str[2]),
            "start_veh_x_A": float(s_veh[0]),
            "start_veh_y_A": float(s_veh[1]),
            "start_veh_z_A": float(s_veh[2]),
            "start_tot_x_A": float(s_tot[0]),
            "start_tot_y_A": float(s_tot[1]),
            "start_tot_z_A": float(s_tot[2]),
            "end_str_x_A": float(e_str[0]),
            "end_str_y_A": float(e_str[1]),
            "end_str_z_A": float(e_str[2]),
            "end_veh_x_A": float(e_veh[0]),
            "end_veh_y_A": float(e_veh[1]),
            "end_veh_z_A": float(e_veh[2]),
            "end_tot_x_A": float(e_tot[0]),
            "end_tot_y_A": float(e_tot[1]),
            "end_tot_z_A": float(e_tot[2]),
            "gstr_x_A": float(gstr[0]),
            "gstr_y_A": float(gstr[1]),
            "gstr_z_A": float(gstr[2]),
            "gveh_x_A": float(gveh[0]),
            "gveh_y_A": float(gveh[1]),
            "gveh_z_A": float(gveh[2]),
            "gtot_x_A": float(gtot[0]),
            "gtot_y_A": float(gtot[1]),
            "gtot_z_A": float(gtot[2]),
            "gstr2_A2": float(np.dot(gstr, gstr)),
            "gveh2_A2": float(np.dot(gveh, gveh)),
            "gtot2_A2": float(np.dot(gtot, gtot)),
            "reward_cross_A2": cross_reward,
            "reward_vector_closure_A": float(np.linalg.norm(closure)),
        }
        reward_rows.append(rec)

    rewards = pd.DataFrame(reward_rows)

    # Telescoping accounting per persistent walker:
    # prefix + all complete pair rewards + terminal observed reward = final coord.
    max_full_accounting = 0.0
    for w, g in rewards.groupby("walker", sort=False):
        g = g.sort_values("episode_index_walker")
        first = g.iloc[0]
        terminal = g.iloc[-1]
        if int(terminal.reward_complete) != 0:
            raise RuntimeError(f"{system}: walker {w} has no censored terminal pair")

        prefix_str = first[["start_str_x_A", "start_str_y_A", "start_str_z_A"]].to_numpy(float)
        prefix_veh = first[["start_veh_x_A", "start_veh_y_A", "start_veh_z_A"]].to_numpy(float)
        prefix_tot = first[["start_tot_x_A", "start_tot_y_A", "start_tot_z_A"]].to_numpy(float)

        complete = g[g["reward_complete"] == 1]
        sum_str = complete[["gstr_x_A", "gstr_y_A", "gstr_z_A"]].sum().to_numpy(float)
        sum_veh = complete[["gveh_x_A", "gveh_y_A", "gveh_z_A"]].sum().to_numpy(float)
        sum_tot = complete[["gtot_x_A", "gtot_y_A", "gtot_z_A"]].sum().to_numpy(float)

        term_str = terminal[["gstr_x_A", "gstr_y_A", "gstr_z_A"]].to_numpy(float)
        term_veh = terminal[["gveh_x_A", "gveh_y_A", "gveh_z_A"]].to_numpy(float)
        term_tot = terminal[["gtot_x_A", "gtot_y_A", "gtot_z_A"]].to_numpy(float)

        rec_str = prefix_str + sum_str + term_str
        rec_veh = prefix_veh + sum_veh + term_veh
        rec_tot = prefix_tot + sum_tot + term_tot

        r_str = rec_str - final_str[int(w)]
        r_veh = rec_veh - final_veh[int(w)]
        r_tot = rec_tot - final_tot[int(w)]

        max_full_accounting = max(
            max_full_accounting,
            float(np.linalg.norm(r_str)),
            float(np.linalg.norm(r_veh)),
            float(np.linalg.norm(r_tot)),
        )

        boundary_rows.append({
            "system": system,
            "c_M": float(first.c_M),
            "walker": int(w),
            "first_episode_id": int(first.episode_id),
            "first_entry_frame": int(first.entry_frame),
            "prefix_dt_ps": float(int(first.entry_frame) * dt_ps),
            "prefix_str_x_A": float(prefix_str[0]),
            "prefix_str_y_A": float(prefix_str[1]),
            "prefix_str_z_A": float(prefix_str[2]),
            "prefix_veh_x_A": float(prefix_veh[0]),
            "prefix_veh_y_A": float(prefix_veh[1]),
            "prefix_veh_z_A": float(prefix_veh[2]),
            "prefix_tot_x_A": float(prefix_tot[0]),
            "prefix_tot_y_A": float(prefix_tot[1]),
            "prefix_tot_z_A": float(prefix_tot[2]),
            "terminal_episode_id": int(terminal.episode_id),
            "terminal_entry_frame": int(terminal.entry_frame),
            "terminal_observed_dt_ps": float(terminal.reward_dt_ps),
            "terminal_str_x_A": float(term_str[0]),
            "terminal_str_y_A": float(term_str[1]),
            "terminal_str_z_A": float(term_str[2]),
            "terminal_veh_x_A": float(term_veh[0]),
            "terminal_veh_y_A": float(term_veh[1]),
            "terminal_veh_z_A": float(term_veh[2]),
            "terminal_tot_x_A": float(term_tot[0]),
            "terminal_tot_y_A": float(term_tot[1]),
            "terminal_tot_z_A": float(term_tot[2]),
            "final_str_x_A": float(final_str[int(w), 0]),
            "final_str_y_A": float(final_str[int(w), 1]),
            "final_str_z_A": float(final_str[int(w), 2]),
            "final_veh_x_A": float(final_veh[int(w), 0]),
            "final_veh_y_A": float(final_veh[int(w), 1]),
            "final_veh_z_A": float(final_veh[int(w), 2]),
            "final_tot_x_A": float(final_tot[int(w), 0]),
            "final_tot_y_A": float(final_tot[int(w), 1]),
            "final_tot_z_A": float(final_tot[int(w), 2]),
            "accounting_residual_str_A": float(np.linalg.norm(r_str)),
            "accounting_residual_veh_A": float(np.linalg.norm(r_veh)),
            "accounting_residual_tot_A": float(np.linalg.norm(r_tot)),
        })

    diag = {
        "max_reward_vector_closure_A": float(max_reward_vec_closure),
        "max_reward_time_diff_ps": float(max_reward_time_diff),
        "bad_exit_to_next_episode": int(bad_exit_to_next_episode),
        "bad_reward_event_count": int(bad_reward_event_count),
        "bad_incoming_vertex": int(bad_incoming_vertex),
        "max_chain_state_diff_A": float(max_chain_state_diff),
        "max_full_accounting_residual_A": float(max_full_accounting),
        "n_reward_complete": int(np.sum(rewards["reward_complete"] == 1)),
        "n_reward_censored": int(np.sum(rewards["reward_complete"] == 0)),
        "n_complete_region_eligible": int(np.sum(rewards["complete_region_eligible"] == 1)),
        "n_history_eligible": int(np.sum(rewards["history_eligible"] == 1)),
    }
    return rewards, pd.DataFrame(boundary_rows), diag


def analyse_system(
    system: str,
    root: Path,
    trajectory_name: str,
    stage4_dir: Path,
    stage7_dir: Path,
    outbase: Path,
    prm: D.Params,
    progress: int,
):
    meta = D.system_meta(system)
    c_M = float(meta["c_M"])
    n_oh = int(meta["n_OH"])
    xyz = root / system / trajectory_name
    if not xyz.exists():
        raise FileNotFoundError(xyz)

    ev_path = stage4_event_path(stage4_dir, system)
    ep_path = stage7_episode_path(stage7_dir, system)
    events = load_events(ev_path, system)
    episodes = load_episodes(ep_path, system)

    print("\n" + "=" * 100)
    print(f"M0 | {system}: {c_M:g} M | N_OH={n_oh}")
    print(f"  trajectory : {xyz}")
    print(f"  Stage 4    : {ev_path}")
    print(f"  Stage 7    : {ep_path}")
    print("  M0 model   : NONE — exact pair/reward representation only")
    print("=" * 100, flush=True)

    dt_ps = prm.saved_dt_fs / 1000.0
    ep_audit = validate_stage7_against_events(events, episodes, dt_ps)

    (
        start_str, start_veh, start_tot,
        direct_msd, direct_blocks, replay_diag
    ) = replay_trajectory(
        system, xyz, events, episodes, prm, progress
    )

    rewards, boundaries, reward_diag = build_rewards(
        system, events, episodes,
        start_str, start_veh, start_tot,
        replay_diag, prm
    )

    diag = {
        "system": system,
        "c_M": c_M,
        "n_OH": n_oh,
        "M0_version": VERSION,
        **{k: v for k, v in ep_audit.items()},
        "n_frames": int(replay_diag["n_frames"]),
        "n_complete_blocks": int(replay_diag["n_complete_blocks"]),
        "initial_identity_fallback": int(replay_diag["initial_identity_fallback"]),
        "old_site_mismatch": int(replay_diag["old_site_mismatch"]),
        "event_frame_mismatch": int(replay_diag["event_frame_mismatch"]),
        "missing_pair_entry_snapshots": int(replay_diag["missing_pair_entry_snapshots"]),
        "max_stage4_jump_vector_diff_A": float(
            replay_diag["max_stage4_jump_vector_diff_A"]
        ),
        **reward_diag,
    }

    # Hard M0 internal invariants. Stage-1 numerical equivalence is checked by
    # the independent validator after all systems are postprocessed.
    hard_zero = [
        "stage7_bad_entry", "stage7_bad_last", "stage7_bad_run_edge",
        "stage7_bad_exit", "stage7_bad_residence",
        "old_site_mismatch", "event_frame_mismatch",
        "missing_pair_entry_snapshots", "bad_exit_to_next_episode",
        "bad_reward_event_count", "bad_incoming_vertex",
    ]
    failed = [k for k in hard_zero if int(diag[k]) != 0]
    if int(diag["stage7_event_accounting_ok"]) != 1:
        failed.append("stage7_event_accounting_ok")
    for k, tol in [
        ("max_stage4_jump_vector_diff_A", 1e-8),
        ("max_reward_vector_closure_A", 1e-10),
        ("max_reward_time_diff_ps", 1e-10),
        ("max_chain_state_diff_A", 1e-12),
        ("max_full_accounting_residual_A", 1e-8),
    ]:
        if not np.isfinite(float(diag[k])) or float(diag[k]) > tol:
            failed.append(k)

    diag["internal_status"] = "PASS" if not failed else "FAIL"
    diag["failed_checks"] = ";".join(failed)
    if failed:
        raise RuntimeError(f"{system}: M0 internal validation failed: {failed}")

    sd = outbase / "canonical" / system
    sd.mkdir(parents=True, exist_ok=True)

    rewards.to_csv(
        sd / "M0_pair_rewards.csv.gz", index=False, compression="gzip"
    )
    boundaries.to_csv(sd / "M0_boundary_rewards.csv", index=False)
    direct_msd.to_csv(sd / "M0_direct_msd.csv", index=False)
    direct_blocks.to_csv(sd / "M0_direct_blocks.csv", index=False)
    pd.DataFrame([diag]).to_csv(sd / "M0_diagnostics.csv", index=False)

    D.write_provenance(
        sd, STAGE, prm,
        {
            "M0_version": VERSION,
            "system": system,
            "trajectory": str(xyz),
            "stage4_event_catalogue": str(ev_path),
            "stage7_pair_catalogue": str(ep_path),
            "reward_convention":
                "post-entry current pair state -> post-entry next pair state",
            "reward_interval":
                "entry event excluded; outgoing edge-renewal event included",
            "stage4_sha256": sha256(ev_path),
            "stage7_sha256": sha256(ep_path),
        }
    )

    print(f"  frames replayed          : {diag['n_frames']:,}")
    print(f"  raw events               : {len(events):,}")
    print(f"  pair episodes            : {len(episodes):,}")
    print(f"  complete pair rewards    : {diag['n_reward_complete']:,}")
    print(f"  complete-region rewards  : {diag['n_complete_region_eligible']:,}")
    print(f"  max jump-vector mismatch : {diag['max_stage4_jump_vector_diff_A']:.3e} A")
    print(f"  max reward closure       : {diag['max_reward_vector_closure_A']:.3e} A")
    print(f"  full accounting residual : {diag['max_full_accounting_residual_A']:.3e} A")
    print(f"  internal validation      : {diag['internal_status']}")
    print(f"  output                   : {sd}", flush=True)


def main():
    ap = argparse.ArgumentParser(
        description="Pipeline2 M0: freeze pair trajectory and exact displacement rewards.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("--root", type=Path, default=PROJECT)
    ap.add_argument("--trajectory-name", default="md_trajectory.xyz")
    ap.add_argument(
        "--stage4-dir", type=Path,
        default=PROJECT / "results" / "tables" / "stage4_relay" / "canonical",
    )
    ap.add_argument(
        "--stage7-dir", type=Path,
        default=PROJECT / "results" / "tables" / "stage7_dimer" / "canonical",
    )
    ap.add_argument(
        "--outdir", type=Path,
        default=PROJECT / "results" / "pipeline2" / "M0_pair_rewards",
    )
    ap.add_argument("--systems", nargs="+", default=D.SYSTEM_ORDER)
    ap.add_argument("--progress", type=int, default=200000)
    args = ap.parse_args()

    prm = D.Params()
    prm.validate()
    if not prm.is_canonical():
        raise RuntimeError("M0 requires the canonical locked Stage-0 parameter set")

    root = args.root.resolve()
    stage4_dir = args.stage4_dir.resolve()
    stage7_dir = args.stage7_dir.resolve()
    outbase = args.outdir.resolve()

    print("#" * 100)
    print(f"PIPELINE2 M0 — PAIR TRAJECTORY AND REWARDS  v{VERSION}")
    print(f"  definitions : v{D.__version__}")
    print(f"  project     : {root}")
    print(f"  output      : {outbase}/canonical/<system>/")
    print("#" * 100)

    for system in args.systems:
        analyse_system(
            system, root, args.trajectory_name,
            stage4_dir, stage7_dir, outbase, prm, args.progress
        )

    D.write_provenance(
        outbase / "canonical", STAGE, prm,
        {
            "M0_version": VERSION,
            "systems": list(args.systems),
            "stage4_dir": str(stage4_dir),
            "stage7_dir": str(stage7_dir),
        }
    )
    print(f"\nM0 calculator complete -> {outbase / 'canonical'}")


if __name__ == "__main__":
    main()
