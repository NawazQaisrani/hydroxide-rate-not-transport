#!/usr/bin/env python3
"""
stage7_dimer.py — STAGE 7: coarse-grained hydroxide transfer-pair dynamics.

Scientific question
-------------------
The locked manuscript tracks hydroxide as a site identity:
    A -> B -> A -> B -> C ...
Every identity change is a raw Grotthuss event.

Stage 7 asks whether some of those raw changes are better regarded as internal
rattling of the same proton-transfer pair.  Each raw event A -> B is mapped to
the UNORDERED oxygen edge

    e = {A, B}.

Consecutive raw events on the same unordered edge are compressed into one
"pair episode".  This is an operational coarse graining of the existing locked
event catalogue; it does NOT redefine the physical hydroxide self coordinate
and it does NOT read the multi-nanosecond XYZ trajectories again.

The four primary tests are:

  1. raw exchanges per pair episode
       <N_raw / N_pair-episode>
     Does concentration trap more raw proton exchange inside one pair?

  2. pair residence time
       tau_pair = t(first event on next edge) - t(first event on current edge)
     Does the active transfer pair persist longer?

  3. pair-exit side
       P[{A,B} -> {B,C}]
     The entry event orients the pair A -> B.  At edge renewal, the old site of
     the renewal event must be one member of {A,B}.  Escape through B is called
     destination-side escape; escape through A is origin-side escape.
     This quantity is intentionally reported as an exit-side/parity diagnostic,
     not automatically equated with the 1 ps "forward" fate of the main paper.

  4. edge-renewal directional memory
     The structural jump that changes the unordered edge is an edge-renewal
     vector q_m.  We compute its event-index correlation
       C_k^edge = <q_m . q_{m+k}>
     and compare C_1^edge/C_0^edge with the raw-jump C_1/C_0 from Stage 1.
     This tests whether collapsing intra-pair rattling removes the strong
     anti-persistence, or whether directional memory survives beyond the pair.

Input
-----
Locked Stage 4 event catalogue only:
    results/tables/stage4_relay/<variant>/<system>/stage4_events.csv.gz

No trajectory is loaded.

Outputs per system
------------------
    stage7_pair_episodes.csv.gz       one row per unordered-edge episode
    stage7_pair_blocks.csv            one row per complete 1 ns block
    stage7_edgecorr_blocks.csv        blockwise edge-renewal C_k
    stage7_diagnostics.csv            invariants / accounting
    provenance.json

Usage
-----
    python stage7_dimer.py \
        --stage4-dir results/tables/stage4_relay/canonical \
        --outdir results/tables/stage7_dimer \
        --systems 25koh

    python stage7_dimer.py --show-config
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "koh_events"))
import definitions as D  # noqa: E402

STAGE = "stage7_dimer"
VERSION = "1.0.0"

SOURCE_COLUMNS = [
    "event_id", "system", "c_M", "frame", "time_ps", "block",
    "complete_block", "walker", "A_old_O", "B_new_O",
    "jump_dx_A", "jump_dy_A", "jump_dz_A", "jump_dr2_A2",
]

INT_COLUMNS = {
    "event_id", "frame", "block", "complete_block", "walker",
    "A_old_O", "B_new_O",
}


@dataclass(frozen=True)
class Stage7Config:
    edge_kmax: int = 30

    def validate(self) -> None:
        if self.edge_kmax < 1:
            raise ValueError("--edge-kmax must be >= 1")

    def variant_tag(self) -> str:
        return "canonical" if self.edge_kmax == 30 else f"edgek{self.edge_kmax}"


def combined_variant(prm: D.Params, cfg: Stage7Config) -> str:
    """Combine Stage-0 and Stage-7 variants without changing Stage-0 semantics."""
    a, b = prm.variant_tag(), cfg.variant_tag()
    if a == "canonical" and b == "canonical":
        return "canonical"
    if a == "canonical":
        return b
    if b == "canonical":
        return a
    return f"{a}__{b}"


def source_path(stage4_dir: Path, system: str) -> Path:
    """Accept the locked catalogue name and the older per-system writer names."""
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
        f"{system}: no Stage 4 event catalogue found under {sd}; tried "
        + ", ".join(p.name for p in candidates)
    )


def load_events(stage4_dir: Path, system: str) -> Tuple[pd.DataFrame, Path]:
    path = source_path(stage4_dir, system)
    header = pd.read_csv(path, nrows=0, compression="infer")
    missing = [c for c in SOURCE_COLUMNS if c not in header.columns]
    if missing:
        raise RuntimeError(f"{system}: Stage 4 catalogue missing columns {missing}")

    dtype: Dict[str, object] = {
        c: ("int64" if c in INT_COLUMNS else "float64")
        for c in SOURCE_COLUMNS if c != "system"
    }
    dtype["system"] = "string"

    ev = pd.read_csv(
        path, usecols=SOURCE_COLUMNS, dtype=dtype,
        compression="infer", low_memory=False
    )
    if ev.empty:
        raise RuntimeError(f"{system}: Stage 4 catalogue is empty")
    if ev["event_id"].duplicated().any():
        dup = int(ev["event_id"].duplicated().sum())
        raise RuntimeError(f"{system}: {dup} duplicate event_id values")
    ev = ev.sort_values(["walker", "frame", "event_id"]).reset_index(drop=True)

    # Canonical unordered edge key.  Keep the integer columns separately so the
    # episode file remains transparent and does not rely on string parsing.
    ev["edge_lo"] = np.minimum(ev["A_old_O"].to_numpy(), ev["B_new_O"].to_numpy())
    ev["edge_hi"] = np.maximum(ev["A_old_O"].to_numpy(), ev["B_new_O"].to_numpy())
    return ev, path


def _vec(row) -> np.ndarray:
    return np.array([row.jump_dx_A, row.jump_dy_A, row.jump_dz_A], dtype=float)


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-14 or nb < 1e-14:
        return np.nan
    return float(np.dot(a, b) / (na * nb))


def construct_pair_episodes(ev: pd.DataFrame, system: str) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """
    Run-length encode the unordered edge independently for each persistent walker.

    Episode lifetime starts at the first raw event on edge e_m and ends at the
    first raw event on e_{m+1}.  The terminal episode of each walker is
    right-censored and is never used for residence-time or exit-side statistics.
    """
    rows: List[Dict[str, object]] = []
    continuity_mismatch = 0
    nonincreasing_time = 0
    internal_edge_direction_mismatch = 0
    edge_renewal_share_mismatch = 0
    parity_mismatch = 0
    episode_id = 0

    for walker, g in ev.groupby("walker", sort=False):
        g = g.sort_values(["frame", "event_id"]).reset_index(drop=True)
        n = len(g)
        if n == 0:
            continue

        # Persistent-walker continuity is a hard prerequisite for the edge
        # coarse graining.
        if n > 1:
            a_next = g["A_old_O"].to_numpy()[1:]
            b_prev = g["B_new_O"].to_numpy()[:-1]
            continuity_mismatch += int(np.sum(a_next != b_prev))
            t = g["time_ps"].to_numpy(dtype=float)
            nonincreasing_time += int(np.sum(np.diff(t) <= 0.0))

        edge = list(zip(g["edge_lo"].astype(int), g["edge_hi"].astype(int)))
        starts = [0]
        for i in range(1, n):
            if edge[i] != edge[i - 1]:
                starts.append(i)
        starts.append(n)

        for irun in range(len(starts) - 1):
            i0, i1 = starts[irun], starts[irun + 1]   # run is [i0, i1)
            run = g.iloc[i0:i1]
            first = run.iloc[0]
            last = run.iloc[-1]
            e_lo, e_hi = int(first.edge_lo), int(first.edge_hi)
            n_raw = int(len(run))

            # On a valid same-edge persistent-walker sequence, each internal
            # raw event must reverse the previous direction.
            if n_raw > 1:
                A = run["A_old_O"].to_numpy(dtype=int)
                B = run["B_new_O"].to_numpy(dtype=int)
                internal_edge_direction_mismatch += int(
                    np.sum((A[1:] != B[:-1]) | (B[1:] != A[:-1]))
                )

            rec: Dict[str, object] = {
                "episode_id": int(episode_id),
                "system": system,
                "c_M": float(first.c_M),
                "walker": int(walker),
                "edge_lo": e_lo,
                "edge_hi": e_hi,
                "entry_event_id": int(first.event_id),
                "last_event_id": int(last.event_id),
                "entry_frame": int(first.frame),
                "last_raw_frame": int(last.frame),
                "entry_time_ps": float(first.time_ps),
                "last_raw_time_ps": float(last.time_ps),
                "entry_block": int(first.block),
                "entry_A": int(first.A_old_O),
                "entry_B": int(first.B_new_O),
                "last_A": int(last.A_old_O),
                "last_B": int(last.B_new_O),
                "n_raw": n_raw,
                "n_internal_same_edge": n_raw - 1,
                "active_span_ps": float(last.time_ps - first.time_ps),
                "censored": 1,
                "analysis_eligible": 0,
                "exit_event_id": -1,
                "exit_frame": -1,
                "exit_time_ps": np.nan,
                "residence_ps": np.nan,
                "quiet_to_escape_ps": np.nan,
                "exit_old_site": -1,
                "exit_new_site": -1,
                "next_edge_lo": -1,
                "next_edge_hi": -1,
                "exit_side": "censored",
                "exit_destination_side": np.nan,
                "exit_origin_side": np.nan,
                "transition_dx_A": np.nan,
                "transition_dy_A": np.nan,
                "transition_dz_A": np.nan,
                "transition_dr2_A2": np.nan,
                "transition_block": -1,
            }

            # Episode is uncensored only when the same walker subsequently
            # changes to a different unordered edge.
            if i1 < n:
                nxt = g.iloc[i1]
                rec["censored"] = 0
                rec["exit_event_id"] = int(nxt.event_id)
                rec["exit_frame"] = int(nxt.frame)
                rec["exit_time_ps"] = float(nxt.time_ps)
                rec["residence_ps"] = float(nxt.time_ps - first.time_ps)
                rec["quiet_to_escape_ps"] = float(nxt.time_ps - last.time_ps)
                rec["exit_old_site"] = int(nxt.A_old_O)
                rec["exit_new_site"] = int(nxt.B_new_O)
                rec["next_edge_lo"] = int(nxt.edge_lo)
                rec["next_edge_hi"] = int(nxt.edge_hi)
                rec["transition_dx_A"] = float(nxt.jump_dx_A)
                rec["transition_dy_A"] = float(nxt.jump_dy_A)
                rec["transition_dz_A"] = float(nxt.jump_dz_A)
                rec["transition_dr2_A2"] = float(nxt.jump_dr2_A2)
                rec["transition_block"] = int(nxt.block)

                old_edge = {e_lo, e_hi}
                new_edge = {int(nxt.edge_lo), int(nxt.edge_hi)}
                shared = old_edge.intersection(new_edge)
                if len(shared) != 1 or int(nxt.A_old_O) not in shared:
                    edge_renewal_share_mismatch += 1

                # The pair is oriented ONLY by its first raw event A_entry -> B_entry.
                # This is deliberately not called the 1 ps forward fate.
                if int(nxt.A_old_O) == int(first.B_new_O):
                    side = "destination"
                    rec["exit_destination_side"] = 1.0
                    rec["exit_origin_side"] = 0.0
                elif int(nxt.A_old_O) == int(first.A_old_O):
                    side = "origin"
                    rec["exit_destination_side"] = 0.0
                    rec["exit_origin_side"] = 1.0
                else:
                    side = "other"
                    rec["exit_destination_side"] = np.nan
                    rec["exit_origin_side"] = np.nan
                rec["exit_side"] = side

                # Under exact two-site rattling, odd n_raw exits through the
                # destination side and even n_raw through the origin side.
                expected = "destination" if (n_raw % 2 == 1) else "origin"
                if side in {"destination", "origin"} and side != expected:
                    parity_mismatch += 1

                # Statistical reduction is restricted to episodes fully
                # contained inside one complete 1 ns block.  This removes block
                # boundary censoring from tau_pair and N_raw/episode.
                run_complete = bool(np.all(run["complete_block"].to_numpy(dtype=int) == 1))
                same_block = (
                    int(first.block) == int(last.block) == int(nxt.block)
                )
                next_complete = int(nxt.complete_block) == 1
                rec["analysis_eligible"] = int(run_complete and next_complete and same_block)

            rows.append(rec)
            episode_id += 1

    episodes = pd.DataFrame(rows)
    diagnostics = {
        "continuity_mismatch": int(continuity_mismatch),
        "nonincreasing_time": int(nonincreasing_time),
        "internal_edge_direction_mismatch": int(internal_edge_direction_mismatch),
        "edge_renewal_share_mismatch": int(edge_renewal_share_mismatch),
        "parity_mismatch": int(parity_mismatch),
    }
    return episodes, diagnostics


def edge_renewal_events(ev: pd.DataFrame) -> pd.DataFrame:
    """
    Return raw events that CHANGE the unordered edge for the same walker.

    The jump vector of the renewal event is q_m.  The first raw event of each
    walker has no preceding pair identity and is therefore not a renewal.
    """
    parts = []
    for walker, g in ev.groupby("walker", sort=False):
        g = g.sort_values(["frame", "event_id"]).copy()
        prev_lo = g["edge_lo"].shift(1)
        prev_hi = g["edge_hi"].shift(1)
        renew = (g["edge_lo"] != prev_lo) | (g["edge_hi"] != prev_hi)
        renew.iloc[0] = False
        h = g.loc[renew].copy()
        if not h.empty:
            h["renewal_index_walker"] = np.arange(len(h), dtype=int)
            parts.append(h)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def edge_correlation_blocks(renew: pd.DataFrame, system: str,
                            c_M: float, kmax: int) -> pd.DataFrame:
    """
    Block-resolved event-index correlations of edge-renewal vectors q_m.

    Pairs are only formed when both q_m and q_{m+k} are in the SAME complete
    1 ns block.  This matches the manuscript's block-first uncertainty logic.
    """
    rows: List[Dict[str, object]] = []
    if renew.empty:
        return pd.DataFrame()

    complete = renew[renew["complete_block"].astype(int) == 1].copy()
    for block, gb in complete.groupby("block", sort=True):
        by_walker = {
            int(w): gw.sort_values(["frame", "event_id"])
            for w, gw in gb.groupby("walker", sort=False)
        }
        all_vecs = []
        for gw in by_walker.values():
            all_vecs.append(gw[["jump_dx_A", "jump_dy_A", "jump_dz_A"]].to_numpy(dtype=float))
        if not all_vecs:
            continue
        v0 = np.concatenate(all_vecs, axis=0)
        c0 = float(np.mean(np.sum(v0 * v0, axis=1))) if len(v0) else np.nan

        for k in range(1, kmax + 1):
            dots, coses = [], []
            n_pairs = 0
            for gw in by_walker.values():
                v = gw[["jump_dx_A", "jump_dy_A", "jump_dz_A"]].to_numpy(dtype=float)
                if len(v) <= k:
                    continue
                a, b = v[:-k], v[k:]
                d = np.sum(a * b, axis=1)
                na = np.linalg.norm(a, axis=1)
                nb = np.linalg.norm(b, axis=1)
                ok = (na > 1e-14) & (nb > 1e-14)
                dots.extend(d[ok].tolist())
                coses.extend((d[ok] / (na[ok] * nb[ok])).tolist())
                n_pairs += int(np.sum(ok))
            if n_pairs == 0:
                continue
            dots_arr = np.asarray(dots, dtype=float)
            cos_arr = np.asarray(coses, dtype=float)
            rows.append({
                "system": system, "c_M": float(c_M), "block": int(block),
                "k": int(k), "n_rows_block": int(n_pairs),
                "Ck_edge": float(np.mean(dots_arr)),
                "C0_edge": c0,
                "Ck_over_C0_edge": float(np.mean(dots_arr) / c0)
                if np.isfinite(c0) and c0 > 0 else np.nan,
                "mean_cos_edge": float(np.mean(cos_arr)),
                "P_edge_forward": float(np.mean(cos_arr > 0.5)),
                "P_edge_backward": float(np.mean(cos_arr < -0.5)),
                "n_pairs": int(n_pairs),
            })
    return pd.DataFrame(rows)


def block_summary(episodes: pd.DataFrame, renew: pd.DataFrame, system: str,
                  c_M: float, n_oh: int, prm: D.Params) -> pd.DataFrame:
    """
    Primary four-test observables reduced once per complete 1 ns block.

    Pair-episode observables use analysis_eligible episodes (fully contained
    between two edge renewals within one complete block).  Renewal-rate
    observables use renewal events whose own event lies in that complete block.
    """
    rows = []
    eligible = episodes[episodes["analysis_eligible"].astype(int) == 1].copy()
    renew_complete = renew[renew["complete_block"].astype(int) == 1].copy()

    # Preserve the Stage-0 block convention even if an individual block happens
    # to contain zero pair episodes.
    blocks = sorted(set(eligible["entry_block"].astype(int)) |
                    set(renew_complete["block"].astype(int)))
    for b in blocks:
        e = eligible[eligible["entry_block"].astype(int) == int(b)]
        r = renew_complete[renew_complete["block"].astype(int) == int(b)]
        if e.empty and r.empty:
            continue

        n_ep = int(len(e))
        n_raw = int(e["n_raw"].sum()) if n_ep else 0
        classifiable = e[e["exit_side"].isin(["destination", "origin"])]

        rec = {
            "system": system, "c_M": float(c_M), "n_OH": int(n_oh),
            "block": int(b), "block_ps": float(prm.block_ps),
            "n_rows_block": n_ep,
            "n_pair_episodes": n_ep,
            "n_raw_in_pair_episodes": n_raw,
            "raw_per_pair_episode": (float(n_raw / n_ep) if n_ep else np.nan),
            "mean_internal_same_edge": (
                float(e["n_internal_same_edge"].mean()) if n_ep else np.nan
            ),
            "fraction_single_raw_episode": (
                float(np.mean(e["n_raw"].to_numpy(dtype=int) == 1)) if n_ep else np.nan
            ),
            "mean_pair_residence_ps": (
                float(e["residence_ps"].mean()) if n_ep else np.nan
            ),
            "median_pair_residence_ps": (
                float(e["residence_ps"].median()) if n_ep else np.nan
            ),
            "p90_pair_residence_ps": (
                float(e["residence_ps"].quantile(0.90)) if n_ep else np.nan
            ),
            "mean_active_span_ps": (
                float(e["active_span_ps"].mean()) if n_ep else np.nan
            ),
            "mean_quiet_to_escape_ps": (
                float(e["quiet_to_escape_ps"].mean()) if n_ep else np.nan
            ),
            "P_exit_destination": (
                float(classifiable["exit_destination_side"].mean())
                if len(classifiable) else np.nan
            ),
            "P_exit_origin": (
                float(classifiable["exit_origin_side"].mean())
                if len(classifiable) else np.nan
            ),
            "n_exit_classifiable": int(len(classifiable)),
            "n_edge_renewals": int(len(r)),
            "edge_renewal_rate_per_OH_ps": (
                float(len(r) / (n_oh * prm.block_ps))
                if n_oh > 0 and prm.block_ps > 0 else np.nan
            ),
        }
        rows.append(rec)
    return pd.DataFrame(rows)


def make_invariants(system: str, ev: pd.DataFrame, episodes: pd.DataFrame,
                    renew: pd.DataFrame, diag_extra: Dict[str, int]) -> Dict[str, object]:
    n_events = int(len(ev))
    n_episode_events = int(episodes["n_raw"].sum()) if not episodes.empty else 0
    n_episodes = int(len(episodes))
    n_censored = int(episodes["censored"].sum()) if not episodes.empty else 0
    n_eligible = int(episodes["analysis_eligible"].sum()) if not episodes.empty else 0
    n_renew = int(len(renew))

    return {
        "system": system,
        "n_source_events": n_events,
        "n_pair_episodes": n_episodes,
        "n_edge_renewals": n_renew,
        "n_censored_episodes": n_censored,
        "n_analysis_eligible_episodes": n_eligible,
        "source_events_reconstructed_from_episodes": n_episode_events,
        "event_accounting_ok": int(n_events == n_episode_events),
        "episodes_not_more_than_events_ok": int(n_episodes <= n_events),
        "renewal_count_ok": int(n_renew == max(n_episodes - int(ev["walker"].nunique()), 0)),
        "walker_continuity_ok": int(diag_extra["continuity_mismatch"] == 0),
        "strict_time_order_ok": int(diag_extra["nonincreasing_time"] == 0),
        "same_edge_alternation_ok": int(diag_extra["internal_edge_direction_mismatch"] == 0),
        "edge_renewal_shared_site_ok": int(diag_extra["edge_renewal_share_mismatch"] == 0),
        "exit_side_parity_ok": int(diag_extra["parity_mismatch"] == 0),
        **diag_extra,
        "boundary_or_terminal_excluded_fraction": (
            float(1.0 - n_eligible / max(n_episodes - n_censored, 1))
        ),
    }


def analyse_system(system: str, stage4_dir: Path, outbase: Path,
                   prm: D.Params, cfg: Stage7Config) -> None:
    meta = D.system_meta(system)
    c_M = float(meta["c_M"])
    n_oh = int(meta["n_OH"])
    variant = combined_variant(prm, cfg)
    sd = outbase / variant / system
    sd.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 96)
    print(f"STAGE 7 | {system}: c={c_M:g} M, N_OH={n_oh}")
    print("  coarse state : unordered transfer edge {A,B}")
    print("  source       : locked Stage 4 event catalogue; XYZ is NOT read")
    print(f"  edge kmax    : {cfg.edge_kmax}")
    print("=" * 96, flush=True)

    ev, source = load_events(stage4_dir, system)
    episodes, extra = construct_pair_episodes(ev, system)
    renew = edge_renewal_events(ev)
    blocks = block_summary(episodes, renew, system, c_M, n_oh, prm)
    corr = edge_correlation_blocks(renew, system, c_M, cfg.edge_kmax)
    inv = make_invariants(system, ev, episodes, renew, extra)

    fatal = [
        "event_accounting_ok", "episodes_not_more_than_events_ok",
        "renewal_count_ok", "walker_continuity_ok", "strict_time_order_ok",
        "same_edge_alternation_ok", "edge_renewal_shared_site_ok",
        "exit_side_parity_ok",
    ]
    bad = [k for k in fatal if int(inv[k]) != 1]
    if bad:
        raise RuntimeError(f"{system}: Stage 7 invariant failure(s): {bad}")

    episodes.to_csv(sd / "stage7_pair_episodes.csv.gz", index=False,
                    compression="gzip")
    blocks.to_csv(sd / "stage7_pair_blocks.csv", index=False)
    corr.to_csv(sd / "stage7_edgecorr_blocks.csv", index=False)
    pd.DataFrame([inv]).to_csv(sd / "stage7_diagnostics.csv", index=False)

    D.write_provenance(
        sd, STAGE, prm,
        {
            "stage7_version": VERSION,
            "system": system,
            "source_event_catalogue": str(source),
            "source_stage": "locked Stage 4",
            "coarse_state": "unordered oxygen transfer edge {A,B}",
            "episode_rule": "maximal consecutive run of identical unordered edge for one walker",
            "residence_definition":
                "time from first event on current edge to first event on next edge",
            "exit_side_definition":
                "relative to episode-entry orientation A_entry -> B_entry",
            "edge_renewal_vector":
                "structural jump vector of first raw event that changes unordered edge",
            "edge_kmax": int(cfg.edge_kmax),
            "statistics":
                "episode observables reduced only for fully contained complete 1 ns blocks",
        }
    )

    print(f"  source raw events : {len(ev):,}")
    print(f"  pair episodes     : {len(episodes):,}")
    print(f"  edge renewals     : {len(renew):,}")
    print(f"  eligible episodes : {int(episodes['analysis_eligible'].sum()):,}")
    if not blocks.empty:
        print(f"  raw/episode       : {blocks['raw_per_pair_episode'].mean():.4f}")
        print(f"  <tau_pair>        : {blocks['mean_pair_residence_ps'].mean():.6f} ps")
        print(f"  P(exit B-side)    : {blocks['P_exit_destination'].mean():.4f}")
    if not corr.empty and (corr["k"] == 1).any():
        print(f"  C1_edge/C0_edge   : "
              f"{corr.loc[corr['k']==1, 'Ck_over_C0_edge'].mean():.4f}")
    print(f"  output             : {sd}")


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Stage 7: unordered transfer-pair / edge coarse graining.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("--stage4-dir", type=Path,
                    default=Path("results/tables/stage4_relay/canonical"))
    ap.add_argument("--outdir", type=Path,
                    default=Path("results/tables/stage7_dimer"))
    ap.add_argument("--systems", nargs="+", default=D.SYSTEM_ORDER)
    ap.add_argument("--edge-kmax", type=int, default=30)
    ap.add_argument("--show-config", action="store_true")
    D.Params.add_arguments(ap)
    args = ap.parse_args()

    prm = D.Params.from_args(args)
    cfg = Stage7Config(edge_kmax=int(args.edge_kmax))
    cfg.validate()
    variant = combined_variant(prm, cfg)

    if args.show_config:
        print(f"stage7 version      : {VERSION}")
        print(f"stage7 variant tag  : {variant}")
        print(f"stage4 input        : {args.stage4_dir}")
        print("coarse state        : unordered transfer edge {A,B}")
        print(f"edge kmax           : {cfg.edge_kmax}")
        print("trajectory read     : no")
        return

    stage4_dir = args.stage4_dir.resolve()
    outbase = args.outdir.resolve()
    print("#" * 96)
    print(f"STAGE 7 — TRANSFER-PAIR COARSE GRAINING  v{VERSION}")
    print(f"  definitions : v{D.__version__}")
    print(f"  variant     : {variant}")
    print(f"  Stage 4     : {stage4_dir}")
    print(f"  output      : {outbase / variant}/<system>/")
    print("#" * 96)

    for system in args.systems:
        analyse_system(system, stage4_dir, outbase, prm, cfg)

    # Aggregate provenance only; scientific aggregation is intentionally Stage 7b.
    (outbase / variant).mkdir(parents=True, exist_ok=True)
    D.write_provenance(
        outbase / variant, STAGE, prm,
        {"stage7_version": VERSION, "systems": list(args.systems),
         "stage4_dir": str(stage4_dir), "edge_kmax": cfg.edge_kmax}
    )
    print(f"\nStage 7 calculator complete -> {outbase / variant}")


if __name__ == "__main__":
    main()
