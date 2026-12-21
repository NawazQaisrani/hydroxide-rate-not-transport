#!/usr/bin/env python3
"""
stage7c_pair_dynamics.py
========================

Stage 7c deepens the unordered transfer-pair coarse graining after the four
primary Stage 7 tests.

Input
-----
The already validated Stage 7 pair-episode catalogue:

    results/tables/stage7_dimer/<variant>/<system>/stage7_pair_episodes.csv.gz

No XYZ trajectory and no Stage 4 catalogue are reread.

New analyses
------------
A. Full pair-episode length distribution
       P(N_raw = n)
   including odd/even parity and block-resolved statistics.

B. Pair survival and escape hazard
       S_pair(t) = P(tau_pair >= t)
   and a discrete conditional escape hazard over a fixed physical-time grid.

C. Clock-free pair-transition fate
   For three successive unordered edges

       e_{m-1} -> e_m -> e_{m+1}

   classify the exit from the central edge e_m as

       onward       : leave through the vertex opposite the entry vertex
       branch_back  : leave through the entry vertex but onto a new edge
       exact_return : e_{m+1} == e_{m-1}

   This is a graph/topology fate and is distinct from the manuscript's
   finite-time BH/SH/Fwd definition.

Outputs per system
------------------
    stage7c_length_blocks.csv
    stage7c_survival_blocks.csv
    stage7c_hazard_blocks.csv
    stage7c_transition_events.csv.gz
    stage7c_transition_blocks.csv
    stage7c_transition_conditionals.csv
    stage7c_diagnostics.csv
    provenance.json

Version 1.0.0
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "koh_events"))
import definitions as D  # noqa: E402

STAGE = "stage7c_pair_dynamics"
VERSION = "1.0.0"

REQUIRED_EPISODE_COLUMNS = [
    "episode_id", "system", "c_M", "walker",
    "edge_lo", "edge_hi",
    "entry_event_id", "entry_frame", "entry_time_ps", "entry_block",
    "entry_A", "entry_B",
    "n_raw", "n_internal_same_edge",
    "censored", "analysis_eligible",
    "residence_ps",
    "exit_event_id", "exit_time_ps",
    "next_edge_lo", "next_edge_hi",
    "exit_side", "exit_destination_side", "exit_origin_side",
]


def default_time_edges() -> np.ndarray:
    """
    Fixed hybrid time grid in ps.

    Fine resolution covers the sub-ps and few-ps regime where most pair exits
    are expected; the tail remains represented up to one full 1 ns block.
    """
    pieces = [
        np.arange(0.0, 1.0001, 0.05),
        np.arange(1.25, 5.0001, 0.25),
        np.arange(5.5, 10.0001, 0.5),
        np.arange(11.0, 20.0001, 1.0),
        np.arange(22.0, 50.0001, 2.0),
        np.arange(55.0, 100.0001, 5.0),
        np.arange(110.0, 200.0001, 10.0),
        np.array([250., 300., 400., 500., 600., 750., 1000.]),
    ]
    x = np.unique(np.concatenate(pieces))
    return x[x >= 0.0]


def load_episodes(indir: Path, system: str) -> pd.DataFrame:
    p = indir / system / "stage7_pair_episodes.csv.gz"
    if not p.exists():
        raise FileNotFoundError(p)

    header = pd.read_csv(p, nrows=0, compression="infer")
    missing = [c for c in REQUIRED_EPISODE_COLUMNS if c not in header.columns]
    if missing:
        raise RuntimeError(
            f"{system}: Stage 7 pair catalogue missing required columns: {missing}"
        )

    e = pd.read_csv(
        p,
        usecols=REQUIRED_EPISODE_COLUMNS,
        compression="infer",
        low_memory=False,
    )
    if e.empty:
        raise RuntimeError(f"{system}: empty Stage 7 pair-episode catalogue")

    int_cols = [
        "episode_id", "walker", "edge_lo", "edge_hi",
        "entry_event_id", "entry_frame", "entry_block",
        "entry_A", "entry_B", "n_raw", "n_internal_same_edge",
        "censored", "analysis_eligible", "exit_event_id",
        "next_edge_lo", "next_edge_hi",
    ]
    for c in int_cols:
        e[c] = pd.to_numeric(e[c], errors="raise").astype(np.int64)

    float_cols = [
        "c_M", "entry_time_ps", "residence_ps", "exit_time_ps",
        "exit_destination_side", "exit_origin_side",
    ]
    for c in float_cols:
        e[c] = pd.to_numeric(e[c], errors="coerce")

    e["system"] = e["system"].astype(str)
    e["exit_side"] = e["exit_side"].astype(str)
    e = e.sort_values(["walker", "entry_time_ps", "episode_id"]).reset_index(drop=True)
    return e


def validate_episode_order(e: pd.DataFrame) -> Dict[str, int]:
    duplicate_episode_id = int(e["episode_id"].duplicated().sum())
    nonpositive_n_raw = int(np.sum(e["n_raw"].to_numpy(dtype=int) < 1))
    negative_residence = int(np.sum(
        e.loc[e["censored"] == 0, "residence_ps"].to_numpy(dtype=float) <= 0.0
    ))

    adjacency_mismatch = 0
    next_edge_mismatch = 0
    same_edge_consecutive = 0
    for walker, g in e.groupby("walker", sort=False):
        g = g.sort_values(["entry_time_ps", "episode_id"]).reset_index(drop=True)
        if len(g) <= 1:
            continue

        for i in range(len(g) - 1):
            a = g.iloc[i]
            b = g.iloc[i + 1]

            ea = (int(a.edge_lo), int(a.edge_hi))
            eb = (int(b.edge_lo), int(b.edge_hi))

            if ea == eb:
                same_edge_consecutive += 1

            if int(a.censored) == 0:
                if (int(a.next_edge_lo), int(a.next_edge_hi)) != eb:
                    next_edge_mismatch += 1

            if len(set(ea).intersection(set(eb))) != 1:
                adjacency_mismatch += 1

    return {
        "duplicate_episode_id": duplicate_episode_id,
        "nonpositive_n_raw": nonpositive_n_raw,
        "negative_or_zero_uncensored_residence": negative_residence,
        "same_edge_consecutive_episodes": same_edge_consecutive,
        "next_edge_catalogue_mismatch": next_edge_mismatch,
        "adjacent_edges_without_one_shared_vertex": adjacency_mismatch,
    }


def eligible_episodes(e: pd.DataFrame) -> pd.DataFrame:
    x = e[
        (e["analysis_eligible"].astype(int) == 1) &
        (e["censored"].astype(int) == 0) &
        np.isfinite(e["residence_ps"].to_numpy(dtype=float)) &
        (e["residence_ps"].to_numpy(dtype=float) > 0.0)
    ].copy()
    if x.empty:
        raise RuntimeError("No analysis-eligible uncensored pair episodes")
    return x


def length_distribution_blocks(e: pd.DataFrame, system: str, c_M: float) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Full exact P(N_raw=n), zero-filled within every block.

    The zero filling is essential: a block in which a particular n is absent
    contributes probability zero rather than disappearing from the SEM.
    """
    x = eligible_episodes(e)
    blocks = sorted(x["entry_block"].astype(int).unique())
    max_n = int(x["n_raw"].max())

    rows = []
    summary = []
    for b in blocks:
        g = x[x["entry_block"].astype(int) == b]
        n = g["n_raw"].to_numpy(dtype=int)
        nb = len(g)

        counts = np.bincount(n, minlength=max_n + 1)
        for k in range(1, max_n + 1):
            count = int(counts[k])
            rows.append({
                "system": system,
                "c_M": float(c_M),
                "block": int(b),
                "n_rows_block": 1,
                "n_raw": int(k),
                "parity": "odd" if (k % 2 == 1) else "even",
                "count": count,
                "probability": float(count / nb),
                "n_episodes_block": int(nb),
            })

        odd = (n % 2 == 1)
        summary.append({
            "system": system,
            "c_M": float(c_M),
            "block": int(b),
            "n_rows_block": int(nb),
            "n_pair_episodes": int(nb),
            "mean_n_raw": float(np.mean(n)),
            "median_n_raw": float(np.median(n)),
            "p90_n_raw": float(np.quantile(n, 0.90)),
            "max_n_raw": int(np.max(n)),
            "P_odd": float(np.mean(odd)),
            "P_even": float(np.mean(~odd)),
            "P_n1": float(np.mean(n == 1)),
            "P_n_ge5": float(np.mean(n >= 5)),
            "P_n_ge10": float(np.mean(n >= 10)),
        })

    return pd.DataFrame(rows), pd.DataFrame(summary)


def survival_hazard_blocks(
    e: pd.DataFrame,
    system: str,
    c_M: float,
    edges: np.ndarray,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Empirical pair survival and interval escape hazard.

    Survival:
        S(t) = P(tau_pair >= t)

    Interval hazard:
        h_j = N(t_j <= tau < t_{j+1})
              / [N(tau >= t_j) * (t_{j+1}-t_j)]

    The hazard is a descriptive discrete-time conditional escape rate.  It is
    not fitted to an exponential model.
    """
    x = eligible_episodes(e)
    blocks = sorted(x["entry_block"].astype(int).unique())

    surv_rows = []
    haz_rows = []

    for b in blocks:
        tau = x.loc[x["entry_block"].astype(int) == b, "residence_ps"].to_numpy(dtype=float)
        if len(tau) == 0:
            continue

        for t in edges:
            surv_rows.append({
                "system": system,
                "c_M": float(c_M),
                "block": int(b),
                "n_rows_block": int(len(tau)),
                "time_ps": float(t),
                "survival": float(np.mean(tau >= t)),
                "n_at_risk": int(np.sum(tau >= t)),
                "n_episodes_block": int(len(tau)),
            })

        for j in range(len(edges) - 1):
            t0, t1 = float(edges[j]), float(edges[j + 1])
            dt = t1 - t0
            at_risk = int(np.sum(tau >= t0))
            exits = int(np.sum((tau >= t0) & (tau < t1)))
            hazard = float(exits / (at_risk * dt)) if at_risk > 0 and dt > 0 else np.nan
            haz_rows.append({
                "system": system,
                "c_M": float(c_M),
                "block": int(b),
                "n_rows_block": int(len(tau)),
                "t_start_ps": t0,
                "t_end_ps": t1,
                "t_mid_ps": 0.5 * (t0 + t1),
                "dt_ps": dt,
                "n_at_risk": at_risk,
                "n_exits": exits,
                "hazard_per_ps": hazard,
            })

    return pd.DataFrame(surv_rows), pd.DataFrame(haz_rows)


def _edge(row) -> Tuple[int, int]:
    return (int(row.edge_lo), int(row.edge_hi))


def construct_transition_events(e: pd.DataFrame, system: str, c_M: float) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """
    Classify triples e_{m-1} -> e_m -> e_{m+1}.

    To preserve block-first statistics, both transitions into and out of the
    central edge must be fully contained in the same complete 1 ns block.
    This is enforced by requiring the previous and central pair episodes to
    have analysis_eligible == 1 and the same entry block.
    """
    rows: List[Dict[str, object]] = []

    invalid_prev_curr_share = 0
    invalid_curr_next_share = 0
    invalid_classification = 0
    same_prev_next_but_wrong_vertex = 0

    for walker, g in e.groupby("walker", sort=False):
        g = g.sort_values(["entry_time_ps", "episode_id"]).reset_index(drop=True)
        if len(g) < 3:
            continue

        for m in range(1, len(g) - 1):
            prev = g.iloc[m - 1]
            cur = g.iloc[m]
            nxt = g.iloc[m + 1]

            # prev -> cur and cur -> next must both be complete within one block.
            if int(prev.analysis_eligible) != 1 or int(cur.analysis_eligible) != 1:
                continue
            if not (
                int(prev.entry_block) == int(cur.entry_block) == int(nxt.entry_block)
            ):
                continue

            ep = set(_edge(prev))
            ec = set(_edge(cur))
            en = set(_edge(nxt))

            shared_in = ep.intersection(ec)
            shared_out = ec.intersection(en)

            if len(shared_in) != 1:
                invalid_prev_curr_share += 1
                continue
            if len(shared_out) != 1:
                invalid_curr_next_share += 1
                continue

            entry_vertex = int(next(iter(shared_in)))
            exit_vertex = int(next(iter(shared_out)))
            other_vertex = int(next(iter(ec - {entry_vertex})))

            if _edge(nxt) == _edge(prev):
                fate = "exact_return"
                if exit_vertex != entry_vertex:
                    same_prev_next_but_wrong_vertex += 1
            elif exit_vertex == other_vertex:
                fate = "onward"
            elif exit_vertex == entry_vertex:
                fate = "branch_back"
            else:
                invalid_classification += 1
                continue

            rows.append({
                "system": system,
                "c_M": float(c_M),
                "walker": int(walker),
                "block": int(cur.entry_block),
                "prev_episode_id": int(prev.episode_id),
                "current_episode_id": int(cur.episode_id),
                "next_episode_id": int(nxt.episode_id),
                "prev_edge_lo": int(prev.edge_lo),
                "prev_edge_hi": int(prev.edge_hi),
                "current_edge_lo": int(cur.edge_lo),
                "current_edge_hi": int(cur.edge_hi),
                "next_edge_lo": int(nxt.edge_lo),
                "next_edge_hi": int(nxt.edge_hi),
                "entry_vertex": entry_vertex,
                "exit_vertex": exit_vertex,
                "other_vertex": other_vertex,
                "pair_fate": fate,
                "current_n_raw": int(cur.n_raw),
                "current_residence_ps": float(cur.residence_ps),
                "current_P_odd": int(int(cur.n_raw) % 2 == 1),
            })

    diag = {
        "invalid_prev_curr_share": int(invalid_prev_curr_share),
        "invalid_curr_next_share": int(invalid_curr_next_share),
        "invalid_transition_classification": int(invalid_classification),
        "exact_return_wrong_exit_vertex": int(same_prev_next_but_wrong_vertex),
    }
    return pd.DataFrame(rows), diag


def transition_block_tables(t: pd.DataFrame, system: str, c_M: float) -> Tuple[pd.DataFrame, pd.DataFrame]:
    if t.empty:
        raise RuntimeError(f"{system}: no eligible pair-transition triples")

    fates = ["onward", "branch_back", "exact_return"]
    rows = []
    cond = []

    for b, g in t.groupby("block", sort=True):
        n = len(g)
        counts = g["pair_fate"].value_counts()

        rec = {
            "system": system,
            "c_M": float(c_M),
            "block": int(b),
            "n_rows_block": int(n),
            "n_transition_triples": int(n),
        }
        for fate in fates:
            k = int(counts.get(fate, 0))
            rec[f"n_{fate}"] = k
            rec[f"P_{fate}"] = float(k / n)
        rec["probability_closure"] = float(
            rec["P_onward"] + rec["P_branch_back"] + rec["P_exact_return"]
        )
        rec["P_exit_entry_vertex_total"] = float(
            rec["P_branch_back"] + rec["P_exact_return"]
        )
        rows.append(rec)

        for fate in fates:
            h = g[g["pair_fate"] == fate]
            cond.append({
                "system": system,
                "c_M": float(c_M),
                "block": int(b),
                "fate": fate,
                "n_rows_block": int(len(h)),
                "n_events": int(len(h)),
                "mean_current_n_raw": (
                    float(h["current_n_raw"].mean()) if len(h) else np.nan
                ),
                "mean_current_residence_ps": (
                    float(h["current_residence_ps"].mean()) if len(h) else np.nan
                ),
                "P_current_odd": (
                    float(h["current_P_odd"].mean()) if len(h) else np.nan
                ),
            })

    return pd.DataFrame(rows), pd.DataFrame(cond)


def diagnostics(
    e: pd.DataFrame,
    length_blocks: pd.DataFrame,
    surv: pd.DataFrame,
    haz: pd.DataFrame,
    transitions: pd.DataFrame,
    trans_blocks: pd.DataFrame,
    order_diag: Dict[str, int],
    trans_diag: Dict[str, int],
) -> Dict[str, object]:

    prob_close_len = 0.0
    for (_, b), g in length_blocks.groupby(["system", "block"]):
        prob_close_len = max(prob_close_len, abs(float(g["probability"].sum()) - 1.0))

    odd_parity_maxdiff = 0.0
    elig = eligible_episodes(e)
    block_odd = (
        elig.assign(P_odd_direct=(elig["n_raw"].astype(int) % 2 == 1).astype(float))
        .groupby("entry_block")["P_odd_direct"].mean()
    )
    block_exit = elig.groupby("entry_block")["exit_destination_side"].mean()
    common = block_odd.index.intersection(block_exit.index)
    if len(common):
        odd_parity_maxdiff = float(np.max(np.abs(block_odd.loc[common] - block_exit.loc[common])))

    survival_nonmonotonic = 0
    survival_s0_maxdiff = 0.0
    for (_, b), g in surv.groupby(["system", "block"]):
        g = g.sort_values("time_ps")
        s = g["survival"].to_numpy(dtype=float)
        if len(s):
            survival_s0_maxdiff = max(survival_s0_maxdiff, abs(float(s[0]) - 1.0))
            survival_nonmonotonic += int(np.sum(np.diff(s) > 1e-12))

    negative_hazard = int(np.sum(
        pd.to_numeric(haz["hazard_per_ps"], errors="coerce").dropna().to_numpy() < -1e-14
    ))

    trans_closure_maxdiff = float(
        np.max(np.abs(trans_blocks["probability_closure"].to_numpy(dtype=float) - 1.0))
    ) if len(trans_blocks) else np.nan

    valid_fates = {"onward", "branch_back", "exact_return"}
    invalid_fate_rows = int(np.sum(~transitions["pair_fate"].isin(valid_fates)))

    result = {
        "stage7c_version": VERSION,
        "n_pair_episodes_total": int(len(e)),
        "n_analysis_eligible_pair_episodes": int(np.sum(e["analysis_eligible"].astype(int) == 1)),
        "n_transition_triples": int(len(transitions)),
        "length_probability_closure_max_abs": prob_close_len,
        "odd_parity_vs_exit_destination_max_abs": odd_parity_maxdiff,
        "survival_S0_max_abs_from_1": survival_s0_maxdiff,
        "survival_nonmonotonic_steps": int(survival_nonmonotonic),
        "negative_hazard_bins": int(negative_hazard),
        "transition_probability_closure_max_abs": trans_closure_maxdiff,
        "invalid_transition_fate_rows": invalid_fate_rows,
        **order_diag,
        **trans_diag,
    }

    fatal_zero = [
        "duplicate_episode_id",
        "nonpositive_n_raw",
        "negative_or_zero_uncensored_residence",
        "same_edge_consecutive_episodes",
        "next_edge_catalogue_mismatch",
        "adjacent_edges_without_one_shared_vertex",
        "survival_nonmonotonic_steps",
        "negative_hazard_bins",
        "invalid_transition_fate_rows",
        "invalid_prev_curr_share",
        "invalid_curr_next_share",
        "invalid_transition_classification",
        "exact_return_wrong_exit_vertex",
    ]
    fatal_small = {
        "length_probability_closure_max_abs": 1e-12,
        "odd_parity_vs_exit_destination_max_abs": 1e-12,
        "survival_S0_max_abs_from_1": 1e-12,
        "transition_probability_closure_max_abs": 1e-12,
    }

    failed = []
    for key in fatal_zero:
        if int(result.get(key, 0)) != 0:
            failed.append(key)
    for key, tol in fatal_small.items():
        val = float(result.get(key, np.inf))
        if not np.isfinite(val) or val > tol:
            failed.append(key)

    result["status"] = "PASS" if not failed else "FAIL"
    result["failed_checks"] = ";".join(failed)
    return result


def analyse_system(system: str, indir: Path, outdir: Path, time_edges: np.ndarray) -> None:
    e = load_episodes(indir, system)
    c_M = float(e["c_M"].iloc[0])

    print("\n" + "=" * 96)
    print(f"STAGE 7c | {system} | c={c_M:g} M")
    print("  input : validated Stage 7 unordered-edge episodes")
    print("  XYZ   : NOT read")
    print("=" * 96, flush=True)

    order_diag = validate_episode_order(e)

    length_blocks, length_summary_blocks = length_distribution_blocks(e, system, c_M)
    surv, haz = survival_hazard_blocks(e, system, c_M, time_edges)
    transitions, trans_diag = construct_transition_events(e, system, c_M)
    trans_blocks, trans_cond = transition_block_tables(transitions, system, c_M)

    diag = diagnostics(
        e, length_blocks, surv, haz, transitions, trans_blocks,
        order_diag, trans_diag
    )
    if diag["status"] != "PASS":
        raise RuntimeError(
            f"{system}: Stage 7c validation failed: {diag['failed_checks']}"
        )

    sd = outdir / system
    sd.mkdir(parents=True, exist_ok=True)

    length_blocks.to_csv(sd / "stage7c_length_blocks.csv", index=False)
    length_summary_blocks.to_csv(sd / "stage7c_length_summary_blocks.csv", index=False)
    surv.to_csv(sd / "stage7c_survival_blocks.csv", index=False)
    haz.to_csv(sd / "stage7c_hazard_blocks.csv", index=False)
    transitions.to_csv(
        sd / "stage7c_transition_events.csv.gz",
        index=False, compression="gzip"
    )
    trans_blocks.to_csv(sd / "stage7c_transition_blocks.csv", index=False)
    trans_cond.to_csv(sd / "stage7c_transition_conditionals.csv", index=False)
    pd.DataFrame([diag]).to_csv(sd / "stage7c_diagnostics.csv", index=False)

    D.write_provenance(
        sd, STAGE, D.Params(),
        {
            "stage7c_version": VERSION,
            "system": system,
            "input_stage": "stage7_dimer",
            "input_catalogue": str(indir / system / "stage7_pair_episodes.csv.gz"),
            "analysis_A": "full exact P(N_raw=n), odd/even parity",
            "analysis_B": "empirical S_pair(t) and discrete escape hazard",
            "analysis_C": "clock-free edge triple fate: onward / branch_back / exact_return",
            "time_grid_ps": [float(x) for x in time_edges],
            "statistics": "complete 1 ns blocks; block-first reduction",
        }
    )

    print(f"  eligible pair episodes : {int(np.sum(e['analysis_eligible']==1)):,}")
    print(f"  transition triples     : {len(transitions):,}")
    print(f"  max N_raw              : {int(eligible_episodes(e)['n_raw'].max())}")
    print(f"  validation             : {diag['status']}")
    print(f"  output                 : {sd}")


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Stage 7c: pair-length, survival/hazard, and edge-transition fate.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument(
        "--indir", type=Path,
        default=Path("results/tables/stage7_dimer/canonical"),
        help="Resolved Stage 7 variant directory"
    )
    ap.add_argument(
        "--outdir", type=Path,
        default=Path("results/tables/stage7_dimer/canonical/stage7c"),
    )
    ap.add_argument("--systems", nargs="+", default=D.SYSTEM_ORDER)
    args = ap.parse_args()

    indir = args.indir.resolve()
    outdir = args.outdir.resolve()
    time_edges = default_time_edges()

    print("#" * 96)
    print(f"STAGE 7c — PAIR-DYNAMICS EXTENSION  v{VERSION}")
    print(f"  definitions : v{D.__version__}")
    print(f"  input       : {indir}/<system>/stage7_pair_episodes.csv.gz")
    print(f"  output      : {outdir}/<system>/")
    print(f"  XYZ read    : NO")
    print("#" * 96)

    for system in args.systems:
        analyse_system(system, indir, outdir, time_edges)

    D.write_provenance(
        outdir, STAGE, D.Params(),
        {
            "stage7c_version": VERSION,
            "systems": list(args.systems),
            "input_dir": str(indir),
        }
    )
    print(f"\nStage 7c calculator complete -> {outdir}")


if __name__ == "__main__":
    main()
