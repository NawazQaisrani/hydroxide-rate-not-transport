#!/usr/bin/env python3
"""Trajectory-free postprocessing for the AEM hydroxide workflow v0.4.1."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy.stats import t as student_t

VERSION = "0.4.1"
FATES = ("exact_return", "branch_back", "onward")
COMPONENTS = ("total", "vehicular", "structural", "cross")


def load_config(path: Path) -> dict:
    return json.loads(path.read_text())


def slope(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    ok = np.isfinite(x) & np.isfinite(y)
    if np.sum(ok) < 2:
        return np.nan
    return float(np.polyfit(x[ok], y[ok], 1)[0])


def vector_columns(prefix):
    return [f"{prefix}_{axis}" for axis in "xyz"]


def ci95(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        return np.nan, np.nan, np.nan, 0
    mean = float(np.mean(values))
    if len(values) == 1:
        return mean, np.nan, np.nan, 1
    sem = float(np.std(values, ddof=1) / np.sqrt(len(values)))
    critical = float(student_t.ppf(0.975, len(values) - 1))
    return mean, sem, critical * sem, len(values)


def km_table(durations, observed, grid):
    """Kaplan--Meier survival on a requested time grid."""
    durations = np.asarray(durations, dtype=float)
    observed = np.asarray(observed, dtype=bool)
    ok = np.isfinite(durations) & (durations >= 0)
    durations, observed = durations[ok], observed[ok]
    event_times = np.unique(durations[observed])
    survival = 1.0
    curve = []
    for t in event_times:
        risk = int(np.sum(durations >= t))
        deaths = int(np.sum((durations == t) & observed))
        if risk:
            survival *= 1.0 - deaths / risk
        curve.append((float(t), float(survival)))
    rows = []
    for t in grid:
        prior = [s for et, s in curve if et <= t]
        rows.append((float(t), float(prior[-1] if prior else 1.0)))
    return rows


def frame_blocks(segment_id, dt_ps, block_ps):
    frames = len(segment_id)
    block_frames = int(round(block_ps / dt_ps))
    frame_block = np.full(frames, -1, dtype=int)
    blocks = []
    tail = 0
    for sid in np.unique(segment_id):
        indices = np.flatnonzero(segment_id == sid)
        if len(indices) and not np.all(np.diff(indices) == 1):
            raise RuntimeError(f"Segment {sid} is not contiguous")
        start = int(indices[0])
        ncomplete = len(indices) // block_frames
        tail += len(indices) - ncomplete * block_frames
        for segment_block in range(ncomplete):
            lo = start + segment_block * block_frames
            hi = lo + block_frames
            block = len(blocks)
            frame_block[lo:hi] = block
            blocks.append((block, int(sid), segment_block, lo, hi))
    return frame_block, blocks, tail


def build_pair_catalog(raw, dt_ps, frame_block, rtot, rveh, rstr, active, epoch):
    """Collapse alternating hops on one unordered edge into renewal episodes."""
    aq = raw[raw.event_type == "aq_to_aq"].sort_values(
        ["segment", "walker", "epoch", "frame", "event_id"]
    )
    episodes = []
    for (segment, walker, ep), group in aq.groupby(
        ["segment", "walker", "epoch"], sort=False
    ):
        current = None
        for row in group.itertuples(index=False):
            edge = tuple(sorted((int(row.old_site_atom), int(row.new_site_atom))))
            if current is None or current["edge"] != edge:
                if current is not None:
                    episodes.append(current)
                current = {
                    "episode_id": len(episodes), "segment": int(segment),
                    "walker": int(walker), "epoch": int(ep), "edge": edge,
                    "edge_a": edge[0], "edge_b": edge[1],
                    "entry_event_id": int(row.event_id),
                    "entry_frame": int(row.frame), "last_frame": int(row.frame),
                    "n_raw_hops": 1,
                }
            else:
                current["last_frame"] = int(row.frame)
                current["n_raw_hops"] += 1
        if current is not None:
            episodes.append(current)

    rewards = []
    if not episodes:
        return pd.DataFrame(), pd.DataFrame()
    event_lookup = raw.set_index("event_id")
    groups = {}
    for i, item in enumerate(episodes):
        groups.setdefault((item["segment"], item["walker"], item["epoch"]), []).append(i)
    for indices in groups.values():
        for pos, idx in enumerate(indices):
            item = episodes[idx]
            prev = episodes[indices[pos - 1]] if pos else None
            nxt = episodes[indices[pos + 1]] if pos + 1 < len(indices) else None
            item["previous_episode_id"] = prev["episode_id"] if prev else -1
            item["next_episode_id"] = nxt["episode_id"] if nxt else -1
            item["next_entry_frame"] = nxt["entry_frame"] if nxt else -1
            item["residence_ps"] = (
                (nxt["entry_frame"] - item["entry_frame"]) * dt_ps if nxt else np.nan
            )
            item["right_censored"] = int(nxt is None)
            item["entry_parity"] = "odd" if item["n_raw_hops"] % 2 else "even"
            item.update({"X_atom": -1, "A_atom": -1, "B_atom": -1,
                         "Y_atom": -1, "pair_fate": "unclassified"})
            if prev is not None:
                shared = set(prev["edge"]) & set(item["edge"])
                if len(shared) == 1:
                    atom_a = int(next(iter(shared)))
                    item["A_atom"] = atom_a
                    item["X_atom"] = int(next(iter(set(prev["edge"]) - {atom_a})))
                    item["B_atom"] = int(next(iter(set(item["edge"]) - {atom_a})))
            if nxt is not None and item["A_atom"] >= 0:
                next_edge = set(nxt["edge"])
                current_edge = set(item["edge"])
                shared_next = current_edge & next_edge
                if len(shared_next) == 1:
                    exit_atom = int(next(iter(shared_next)))
                    item["Y_atom"] = int(next(iter(next_edge - {exit_atom})))
                    previous_edge = {item["X_atom"], item["A_atom"]}
                    if next_edge == previous_edge:
                        item["pair_fate"] = "exact_return"
                    elif item["A_atom"] in next_edge:
                        item["pair_fate"] = "branch_back"
                    elif item["B_atom"] in next_edge:
                        item["pair_fate"] = "onward"

            if nxt is None:
                continue
            f0, f1, walker = item["entry_frame"], nxt["entry_frame"], item["walker"]
            same_block = (
                0 <= f0 < len(frame_block) and 0 <= f1 < len(frame_block)
                and frame_block[f0] >= 0 and frame_block[f0] == frame_block[f1]
            )
            same_identity = (
                same_block and active[f0, walker] and active[f1, walker]
                and epoch[f0, walker] == epoch[f1, walker]
            )
            if not same_identity:
                continue
            gt = rtot[f1, walker] - rtot[f0, walker]
            gv = rveh[f1, walker] - rveh[f0, walker]
            gs = rstr[f1, walker] - rstr[f0, walker]
            terminal = event_lookup.loc[int(nxt["entry_event_id"])]
            q = terminal[["dstr_x_A", "dstr_y_A", "dstr_z_A"]].to_numpy(dtype=float)
            internal = gs - q
            record = {
                "episode_id": item["episode_id"], "segment": item["segment"],
                "walker": walker, "epoch": item["epoch"],
                "entry_frame": f0, "next_entry_frame": f1,
                "block": int(frame_block[f0]), "pair_fate": item["pair_fate"],
                "n_raw_hops": item["n_raw_hops"],
                "X_atom": item["X_atom"], "A_atom": item["A_atom"],
                "B_atom": item["B_atom"], "Y_atom": item["Y_atom"],
            }
            for label, vector in (("g_total", gt), ("g_veh", gv), ("g_str", gs),
                                  ("g_internal", internal), ("g_terminal", q)):
                record.update({f"{label}_{axis}": float(vector[j]) for j, axis in enumerate("xyz")})
                record[f"{label}2_A2"] = float(vector @ vector)
            record["g_cross_A2"] = float(2.0 * gv @ gs)
            record["g_internal_terminal_cross_A2"] = float(2.0 * internal @ q)
            rewards.append(record)

    episode_frame = pd.DataFrame(episodes)
    episode_frame = episode_frame.drop(columns=["edge"], errors="ignore")
    return episode_frame, pd.DataFrame(rewards)


def sequence_correlations(rewards, kmax):
    """Pair-renewal correlations, preserving segment/walker/epoch/block chains."""
    accum = []
    grouped = rewards.sort_values(["segment", "walker", "epoch", "entry_frame"]).groupby(
        ["segment", "walker", "epoch", "block"], sort=False
    )
    for block, rb in rewards.groupby("block", sort=True):
        sequences = [g for key, g in grouped if key[-1] == block]
        for lag in range(kmax + 1):
            values = {name: [] for name in (
                "total", "vehicular", "structural", "structural_classified",
                "cross_sv", "cross_vs",
            )}
            fate_values = {fate: [] for fate in FATES}
            pathway = {(left, right): [] for left in FATES for right in FATES}
            for group in sequences:
                total = group[vector_columns("g_total")].to_numpy(float)
                veh = group[vector_columns("g_veh")].to_numpy(float)
                structural = group[vector_columns("g_str")].to_numpy(float)
                if len(group) <= lag:
                    continue
                if lag == 0:
                    values["total"].extend(np.einsum("ij,ij->i", total, total))
                    values["vehicular"].extend(np.einsum("ij,ij->i", veh, veh))
                    values["structural"].extend(np.einsum("ij,ij->i", structural, structural))
                    values["cross_sv"].extend(np.einsum("ij,ij->i", structural, veh))
                    values["cross_vs"].extend(np.einsum("ij,ij->i", veh, structural))
                else:
                    values["total"].extend(np.einsum("ij,ij->i", total[:-lag], total[lag:]))
                    values["vehicular"].extend(np.einsum("ij,ij->i", veh[:-lag], veh[lag:]))
                    values["structural"].extend(np.einsum("ij,ij->i", structural[:-lag], structural[lag:]))
                    values["cross_sv"].extend(np.einsum("ij,ij->i", structural[:-lag], veh[lag:]))
                    values["cross_vs"].extend(np.einsum("ij,ij->i", veh[:-lag], structural[lag:]))

                fate = group.pair_fate.to_numpy(str)
                classified = np.isin(fate, FATES)
                masked_all = np.where(classified[:, None], structural, 0.0)
                if lag == 0:
                    values["structural_classified"].extend(
                        np.einsum("ij,ij->i", masked_all, masked_all)
                    )
                else:
                    values["structural_classified"].extend(
                        np.einsum("ij,ij->i", masked_all[:-lag], masked_all[lag:])
                    )
                for name in FATES:
                    masked = np.where((fate == name)[:, None], structural, 0.0)
                    if lag == 0:
                        fate_values[name].extend(np.einsum("ij,ij->i", masked, masked))
                    else:
                        fate_values[name].extend(np.einsum("ij,ij->i", masked[:-lag], masked[lag:]))
                for left in FATES:
                    gl = np.where((fate == left)[:, None], structural, 0.0)
                    for right in FATES:
                        gr = np.where((fate == right)[:, None], structural, 0.0)
                        if lag == 0:
                            pathway[(left, right)].extend(np.einsum("ij,ij->i", gl, gr))
                        else:
                            pathway[(left, right)].extend(np.einsum("ij,ij->i", gl[:-lag], gr[lag:]))
            row = {"block": int(block), "k": lag, "samples": len(values["total"])}
            row.update({f"G_{name}_A2": float(np.mean(items)) if items else np.nan
                        for name, items in values.items()})
            accum.append(row)
            for fate, items in fate_values.items():
                yield "fate", {"block": int(block), "k": lag, "fate": fate,
                               "G_A2": float(np.mean(items)) if items else np.nan,
                               "samples": len(items)}
            for (left, right), items in pathway.items():
                yield "pathway", {"block": int(block), "k": lag,
                                  "fate_left": left, "fate_right": right,
                                  "G_A2": float(np.mean(items)) if items else np.nan,
                                  "samples": len(items)}
    for row in accum:
        yield "correlation", row


def boundary_window_table(rewards, rate_by_block, kmax):
    """Exact displacement/correlation closure on identical renewal windows."""
    rows = []
    groups = rewards.sort_values(["segment", "walker", "epoch", "entry_frame"]).groupby(
        ["segment", "walker", "epoch", "block"], sort=False
    )
    for block in sorted(rewards.block.unique()) if len(rewards) else []:
        sequences = [g for key, g in groups if key[-1] == block]
        rate = float(rate_by_block.get(int(block), np.nan))
        for window in range(1, kmax + 1):
            direct = {name: [] for name in COMPONENTS}
            expanded = {name: [] for name in COMPONENTS}
            for group in sequences:
                vectors = {
                    "total": group[vector_columns("g_total")].to_numpy(float),
                    "vehicular": group[vector_columns("g_veh")].to_numpy(float),
                    "structural": group[vector_columns("g_str")].to_numpy(float),
                }
                n = len(group)
                if n < window:
                    continue
                for start in range(n - window + 1):
                    stop = start + window
                    sums = {name: value[start:stop].sum(axis=0) for name, value in vectors.items()}
                    direct["total"].append(float(sums["total"] @ sums["total"]))
                    direct["vehicular"].append(float(sums["vehicular"] @ sums["vehicular"]))
                    direct["structural"].append(float(sums["structural"] @ sums["structural"]))
                    direct["cross"].append(float(2.0 * sums["vehicular"] @ sums["structural"]))
                    for name in ("total", "vehicular", "structural"):
                        values = vectors[name][start:stop]
                        value = float(np.sum(values * values))
                        for lag in range(1, window):
                            value += 2.0 * float(np.sum(values[:-lag] * values[lag:]))
                        expanded[name].append(value)
                    veh = vectors["vehicular"][start:stop]
                    structural = vectors["structural"][start:stop]
                    value = 2.0 * float(np.sum(veh * structural))
                    for lag in range(1, window):
                        value += 2.0 * float(
                            np.sum(veh[:-lag] * structural[lag:])
                            + np.sum(structural[:-lag] * veh[lag:])
                        )
                    expanded["cross"].append(value)
            for component in COMPONENTS:
                dmean = float(np.mean(direct[component])) if direct[component] else np.nan
                emean = float(np.mean(expanded[component])) if expanded[component] else np.nan
                rows.append({
                    "block": int(block), "K": window, "component": component,
                    "samples": len(direct[component]), "direct_msd_A2": dmean,
                    "expanded_msd_A2": emean, "closure_A2": dmean - emean,
                    "D_boundary_A2_ps": rate * dmean / (6.0 * window)
                    if np.isfinite(rate) and np.isfinite(dmean) else np.nan,
                })
    return pd.DataFrame(rows, columns=[
        "block", "K", "component", "samples", "direct_msd_A2",
        "expanded_msd_A2", "closure_A2", "D_boundary_A2_ps",
    ])


def process_environment(out, episodes, rewards, frame_block, cfg):
    env_path = out / "AEM_pair_renewal_environment.csv.gz"
    candidates_path = out / "AEM_pair_candidate_geometry.csv.gz"
    pair_columns = [
        "episode_id", "block", "pair_fate", "entry_event_id", "escape_event_id",
        "X_atom", "A_atom", "B_atom", "Y_atom", "actual_exact_return",
        "actual_entry_side", "candidate_count", "actual_target_eligible",
        "previous_X_eligible", "null_p_exact_return", "null_p_entry_side",
    ]
    descriptors = [
        "water_hbond_partners", "water_hbond_donors", "water_hbond_acceptors",
        "polymer_hbond_acceptors", "nearest_n_A", "n_n_contacts",
        "nearest_polymer_heavy_A", "aq_shell_count",
    ]
    descriptor_columns = [
        f"{phase}_{label}_{descriptor}"
        for phase in ("entry_post", "escape_pre")
        for label in ("X", "A", "B")
        for descriptor in descriptors
    ]
    if not env_path.exists() or not candidates_path.exists() or episodes.empty:
        pair_events = pd.DataFrame(columns=pair_columns + descriptor_columns)
        null_events = pd.DataFrame(columns=[
            "episode_id", "block", "candidate_o_atom", "null_weight",
            "is_previous_X", "is_entry_side", "oo_distance_A", "max_donor_angle_deg",
        ])
        pair_events.to_csv(out / "AEM_environment_pair_events.csv.gz", index=False, compression="gzip")
        null_events.to_csv(out / "AEM_environment_null_events.csv.gz", index=False, compression="gzip")
        pd.DataFrame(columns=["block", "pair_fate", "n", "mean_null_p_exact_return",
                              "mean_candidate_count", "target_coverage"]).to_csv(
                                  out / "AEM_environment_structure_blocks.csv", index=False)
        return pair_events, null_events

    env = pd.read_csv(env_path, compression="gzip")
    candidates = pd.read_csv(candidates_path, compression="gzip")
    env_lookup = env.set_index("event_id", drop=False)
    candidate_groups = {int(key): value for key, value in candidates.groupby("event_id")}
    ep_lookup = episodes.set_index("episode_id")
    distance = float(cfg.get("environment_null_distance_A", 3.3))
    angle = float(cfg.get("environment_null_angle_deg", 130.0))
    pair_rows, null_rows = [], []
    for reward in rewards.itertuples(index=False):
        if reward.pair_fate not in FATES:
            continue
        episode = ep_lookup.loc[int(reward.episode_id)]
        next_id = int(episode.next_episode_id)
        if next_id < 0:
            continue
        next_episode = ep_lookup.loc[next_id]
        entry_event = int(episode.entry_event_id)
        escape_event = int(next_episode.entry_event_id)
        if entry_event not in env_lookup.index or escape_event not in env_lookup.index:
            continue
        entry_env = env_lookup.loc[entry_event]
        escape_env = env_lookup.loc[escape_event]
        pool = candidate_groups.get(escape_event, pd.DataFrame())
        if len(pool):
            eligible = pool[
                (pool.oo_distance_A <= distance)
                & (pool.max_donor_angle_deg.fillna(-np.inf) >= angle)
            ].copy()
        else:
            eligible = pool
        count = len(eligible)
        previous_x = int(reward.X_atom)
        central_a, central_b = int(reward.A_atom), int(reward.B_atom)
        actual_target = int(next_episode.B_atom) if int(next_episode.B_atom) >= 0 else int(
            env_lookup.loc[escape_event, "B_atom"]
        )
        x_ok = bool(len(eligible) and np.any(eligible.candidate_o_atom == previous_x))
        target_ok = bool(len(eligible) and np.any(eligible.candidate_o_atom == actual_target))
        # At escape, the carrier is one member of the central pair. A-side
        # candidates correspond to leaving through A; exact return additionally
        # reselects X. The null pool is conditional on the observed carrier.
        escape_carrier = int(escape_env.A_atom)
        entry_side = escape_carrier == central_a
        null_exact = (1.0 / count) if count and entry_side and x_ok else 0.0
        null_entry = 1.0 if entry_side and count else 0.0
        record = {
            "episode_id": int(reward.episode_id), "block": int(reward.block),
            "pair_fate": reward.pair_fate, "entry_event_id": entry_event,
            "escape_event_id": escape_event, "X_atom": previous_x,
            "A_atom": central_a, "B_atom": central_b, "Y_atom": int(reward.Y_atom),
            "actual_exact_return": int(reward.pair_fate == "exact_return"),
            "actual_entry_side": int(reward.pair_fate in ("exact_return", "branch_back")),
            "candidate_count": count, "actual_target_eligible": int(target_ok),
            "previous_X_eligible": int(x_ok), "null_p_exact_return": null_exact,
            "null_p_entry_side": null_entry,
        }
        for phase, source in (("entry_post", entry_env), ("escape_pre", escape_env)):
            for label in ("X", "A", "B"):
                for descriptor in descriptors:
                    key = f"{'post' if phase == 'entry_post' else 'pre'}_{label}_{descriptor}"
                    record[f"{phase}_{label}_{descriptor}"] = source.get(key, np.nan)
        pair_rows.append(record)
        if count:
            weight = 1.0 / count
            for candidate in eligible.itertuples(index=False):
                atom = int(candidate.candidate_o_atom)
                null_rows.append({
                    "episode_id": int(reward.episode_id), "block": int(reward.block),
                    "candidate_o_atom": atom, "null_weight": weight,
                    "is_previous_X": int(atom == previous_x),
                    "is_entry_side": int(entry_side),
                    "oo_distance_A": float(candidate.oo_distance_A),
                    "max_donor_angle_deg": float(candidate.max_donor_angle_deg),
                })
    pair_events = pd.DataFrame(pair_rows, columns=pair_columns + descriptor_columns)
    null_events = pd.DataFrame(null_rows, columns=[
        "episode_id", "block", "candidate_o_atom", "null_weight",
        "is_previous_X", "is_entry_side", "oo_distance_A", "max_donor_angle_deg",
    ])
    pair_events.to_csv(out / "AEM_environment_pair_events.csv.gz", index=False, compression="gzip")
    null_events.to_csv(out / "AEM_environment_null_events.csv.gz", index=False, compression="gzip")
    structure = []
    if len(pair_events):
        for (block, fate), group in pair_events.groupby(["block", "pair_fate"], sort=True):
            structure.append({
                "block": int(block), "pair_fate": fate, "n": len(group),
                "mean_null_p_exact_return": float(group.null_p_exact_return.mean()),
                "mean_candidate_count": float(group.candidate_count.mean()),
                "target_coverage": float(group.actual_target_eligible.mean()),
            })
    pd.DataFrame(structure, columns=["block", "pair_fate", "n",
                                     "mean_null_p_exact_return", "mean_candidate_count",
                                     "target_coverage"]).to_csv(
                                         out / "AEM_environment_structure_blocks.csv", index=False)
    return pair_events, null_events


def reblocking_summary(transport, topology, cfg):
    base = transport.merge(
        topology[["block", "p_exact_return", "p_entry_side", "p_X_given_A"]],
        on="block", how="left",
    )
    metrics = cfg.get("uncertainty_metrics", [
        "D_total_A2_ps", "D_vehicular_A2_ps", "D_structural_A2_ps",
        "D_cross_A2_ps", "raw_hop_rate_per_defect_ps", "p_exact_return",
    ])
    factors = cfg.get("reblock_factors", [1, 2, 4, 5, 10])
    source_blocks_total = len(base)
    rows = []
    for factor in sorted(set(map(int, factors))):
        if factor < 1:
            continue
        grouped_values = {metric: [] for metric in metrics}
        source_blocks_used = 0
        for _, segment in base.groupby("segment", sort=False):
            segment = segment.sort_values("segment_block")
            complete = len(segment) // factor
            source_blocks_used += complete * factor
            for index in range(complete):
                chunk = segment.iloc[index * factor:(index + 1) * factor]
                for metric in metrics:
                    if metric in chunk:
                        grouped_values[metric].append(float(chunk[metric].mean()))
        coverage = (source_blocks_used / source_blocks_total
                    if source_blocks_total else np.nan)
        reblocked_chunks = (source_blocks_used // factor if factor else 0)
        for metric, values in grouped_values.items():
            mean, sem, half, n = ci95(values)
            critical = (float(student_t.ppf(0.975, n - 1))
                        if n > 1 else np.nan)
            rows.append({"reblock_factor": factor,
                         "reblock_duration_ps": factor * float(cfg["block_ps"]),
                         "metric": metric, "n_blocks": n,
                         "reblocked_chunks": reblocked_chunks,
                         "source_blocks_used": source_blocks_used,
                         "source_blocks_total": source_blocks_total,
                         "coverage_fraction": coverage,
                         "full_coverage": bool(source_blocks_used == source_blocks_total),
                         "ci_method": "student_t", "ci95_critical": critical,
                         "mean": mean, "sem": sem,
                         "ci95_half_width": half})
    return pd.DataFrame(rows, columns=[
        "reblock_factor", "reblock_duration_ps", "metric", "n_blocks",
        "reblocked_chunks", "source_blocks_used", "source_blocks_total", "coverage_fraction",
        "full_coverage", "ci_method", "ci95_critical", "mean", "sem",
        "ci95_half_width",
    ])


def finish_v04(out, cfg, raw, exposure, transport, frame_block, blocks,
               dt_ps, segment_id, active, epoch, rtot, rveh, rstr):
    episodes, rewards = build_pair_catalog(
        raw, dt_ps, frame_block, rtot, rveh, rstr, active, epoch
    )
    if episodes.empty:
        episodes = pd.DataFrame(columns=[
            "episode_id", "segment", "walker", "epoch", "edge_a", "edge_b",
            "entry_event_id", "entry_frame", "last_frame", "n_raw_hops",
            "previous_episode_id", "next_episode_id", "next_entry_frame",
            "residence_ps", "right_censored", "entry_parity", "X_atom",
            "A_atom", "B_atom", "Y_atom", "pair_fate",
        ])
    if rewards.empty:
        reward_columns = [
            "episode_id", "segment", "walker", "epoch", "entry_frame",
            "next_entry_frame", "block", "pair_fate", "n_raw_hops",
            "X_atom", "A_atom", "B_atom", "Y_atom",
        ]
        for name in ("g_total", "g_veh", "g_str", "g_internal", "g_terminal"):
            reward_columns.extend(vector_columns(name) + [f"{name}2_A2"])
        reward_columns.extend(["g_cross_A2", "g_internal_terminal_cross_A2"])
        rewards = pd.DataFrame(columns=reward_columns)

    episodes["block"] = [frame_block[int(x)] if 0 <= int(x) < len(frame_block) else -1
                         for x in episodes.entry_frame]
    # The final episode in each identity interval is censored by membrane
    # capture, segment end, or trajectory end rather than silently discarded.
    segment_ends = {int(s): int(np.flatnonzero(segment_id == s)[-1])
                    for s in np.unique(segment_id)}
    captures = raw[raw.event_type == "aq_to_membrane"]
    for idx in episodes.index[episodes.right_censored == 1]:
        row = episodes.loc[idx]
        match = captures[
            (captures.segment == row.segment) & (captures.walker == row.walker)
            & (captures.epoch == row.epoch) & (captures.frame >= row.entry_frame)
        ]
        end = int(match.frame.min()) if len(match) else segment_ends[int(row.segment)]
        episodes.loc[idx, "residence_ps"] = max(0, end - int(row.entry_frame)) * dt_ps
        episodes.loc[idx, "censor_reason"] = "membrane" if len(match) else "segment_or_terminal"
    episodes.loc[episodes.right_censored == 0, "censor_reason"] = "observed_renewal"
    episodes.to_csv(out / "AEM_pair_episodes.csv.gz", index=False, compression="gzip")
    rewards.to_csv(out / "AEM_pair_rewards.csv.gz", index=False, compression="gzip")

    topology_rows = []
    for block, group in episodes[(episodes.block >= 0) & episodes.pair_fate.isin(FATES)].groupby("block"):
        counts = group.pair_fate.value_counts()
        total = len(group)
        exact = int(counts.get("exact_return", 0))
        branch = int(counts.get("branch_back", 0))
        onward = int(counts.get("onward", 0))
        entry = exact + branch
        even = int(np.sum(group.n_raw_hops.to_numpy(int) % 2 == 0))
        topology_rows.append({
            "block": int(block), "n_fates": total, "n_exact_return": exact,
            "n_branch_back": branch, "n_onward": onward,
            "n_entry_side": entry, "n_even_parity": even,
            "p_exact_return": exact / total, "p_branch_back": branch / total,
            "p_onward": onward / total, "p_entry_side": entry / total,
            "p_X_given_A": exact / entry if entry else np.nan,
            "factorized_p_exact": (entry / total) * (exact / entry) if entry else 0.0,
            "parity_entry_side_residual": (entry - even) / total,
        })
    topology_columns = [
        "block", "n_fates", "n_exact_return", "n_branch_back", "n_onward",
        "n_entry_side", "n_even_parity", "p_exact_return", "p_branch_back",
        "p_onward", "p_entry_side", "p_X_given_A", "factorized_p_exact",
        "parity_entry_side_residual",
    ]
    topology = pd.DataFrame(topology_rows, columns=topology_columns)
    topology.to_csv(out / "AEM_pair_topology_blocks.csv", index=False)
    topology[["block", "n_fates", "n_exact_return", "n_branch_back", "n_onward", "n_entry_side",
              "p_exact_return", "p_branch_back", "p_onward", "p_entry_side",
              "p_X_given_A"]].to_csv(out / "AEM_pair_fate_blocks.csv", index=False)

    # Residence distributions, survival, and competing exit hazards.
    residence_bins = np.asarray(cfg.get(
        "residence_bins_ps", [0, .01, .02, .05, .1, .2, .5, 1, 2, 5, 10]
    ), dtype=float)
    survival_grid = np.asarray(cfg.get(
        "survival_lags_ps", [.01, .02, .05, .1, .2, .5, 1, 2, 5, 10]
    ), dtype=float)
    residence_rows, survival_rows, hazard_rows = [], [], []
    for block, group in episodes[episodes.block >= 0].groupby("block"):
        durations = group.residence_ps.to_numpy(float)
        observed = (group.right_censored.to_numpy(int) == 0)
        hist, edges = np.histogram(durations[observed], bins=residence_bins)
        for left, right, count in zip(edges[:-1], edges[1:], hist):
            residence_rows.append({"block": int(block), "left_ps": left,
                                   "right_ps": right, "count": int(count),
                                   "density_per_ps": count / (np.sum(hist) * (right-left))
                                   if np.sum(hist) and right > left else np.nan})
        for lag, survival in km_table(durations, observed, survival_grid):
            survival_rows.append({"block": int(block), "lag_ps": lag,
                                  "survival": survival, "n_episodes": len(group),
                                  "n_censored": int(np.sum(~observed))})
        for left, right in zip(residence_bins[:-1], residence_bins[1:]):
            risk = int(np.sum(durations >= left))
            row = {"block": int(block), "left_ps": left, "right_ps": right,
                   "at_risk": risk}
            for fate in FATES:
                exits = int(np.sum(observed & (durations >= left) & (durations < right)
                                   & (group.pair_fate.to_numpy(str) == fate)))
                row[f"n_{fate}"] = exits
                row[f"hazard_{fate}"] = exits / risk if risk else np.nan
            hazard_rows.append(row)
    pd.DataFrame(residence_rows, columns=[
        "block", "left_ps", "right_ps", "count", "density_per_ps",
    ]).to_csv(out / "AEM_pair_residence_bins.csv", index=False)
    pd.DataFrame(survival_rows, columns=[
        "block", "lag_ps", "survival", "n_episodes", "n_censored",
    ]).to_csv(out / "AEM_pair_survival_blocks.csv", index=False)
    pd.DataFrame(hazard_rows, columns=[
        "block", "left_ps", "right_ps", "at_risk",
        "n_exact_return", "hazard_exact_return",
        "n_branch_back", "hazard_branch_back", "n_onward", "hazard_onward",
    ]).to_csv(out / "AEM_pair_competing_risk_hazards.csv", index=False)
    thresholds = []
    for threshold in cfg.get("residence_thresholds_ps", [.05, .1, .2, .5, 1.0]):
        observed = episodes[(episodes.right_censored == 0) & np.isfinite(episodes.residence_ps)]
        thresholds.append({"threshold_ps": threshold, "n": len(observed),
                           "fraction_ge_threshold": float(np.mean(observed.residence_ps >= threshold))
                           if len(observed) else np.nan})
    pd.DataFrame(thresholds, columns=[
        "threshold_ps", "n", "fraction_ge_threshold",
    ]).to_csv(out / "AEM_pair_residence_thresholds.csv", index=False)

    kmax = int(cfg.get("pair_memory_kmax", 30))
    correlation_rows, fate_memory_rows, pathway_rows = [], [], []
    for kind, row in sequence_correlations(rewards, kmax) if len(rewards) else []:
        if kind == "correlation":
            correlation_rows.append(row)
        elif kind == "fate":
            fate_memory_rows.append(row)
        else:
            pathway_rows.append(row)
    correlation_columns = [
        "block", "k", "samples", "G_total_A2", "G_vehicular_A2",
        "G_structural_A2", "G_structural_classified_A2",
        "G_cross_sv_A2", "G_cross_vs_A2",
    ]
    correlations = pd.DataFrame(correlation_rows, columns=correlation_columns)
    correlations.to_csv(out / "AEM_pair_correlation_blocks.csv", index=False)
    pd.DataFrame(fate_memory_rows, columns=["block", "k", "fate", "G_A2", "samples"]).to_csv(
        out / "AEM_pair_fate_memory_blocks.csv", index=False)
    pathways = pd.DataFrame(pathway_rows, columns=[
        "block", "k", "fate_left", "fate_right", "G_A2", "samples",
    ])
    pathways.to_csv(out / "AEM_pair_cross_pathway_lag_blocks.csv", index=False)
    if len(correlations):
        correlations[["block", "k", "samples", "G_structural_A2"]].rename(
            columns={"G_structural_A2": "Gstr_A2"}
        ).to_csv(out / "AEM_pair_memory_blocks.csv", index=False)
        cross = correlations[["block", "k", "samples", "G_cross_sv_A2", "G_cross_vs_A2"]].copy()
        cross["Gcross_A2"] = np.where(
            cross.k == 0, 2.0 * cross.G_cross_sv_A2,
            cross.G_cross_sv_A2 + cross.G_cross_vs_A2,
        )
        cross[["block", "k", "samples", "Gcross_A2"]].to_csv(
            out / "AEM_pair_cross_blocks.csv", index=False)
    else:
        pd.DataFrame(columns=["block", "k", "samples", "Gstr_A2"]).to_csv(
            out / "AEM_pair_memory_blocks.csv", index=False)
        pd.DataFrame(columns=["block", "k", "samples", "Gcross_A2"]).to_csv(
            out / "AEM_pair_cross_blocks.csv", index=False)

    # Finite-K Green--Kubo sums and exact same-boundary representation check.
    corr_diff_rows, factor_rows = [], []
    rate_by_block = {}
    for block, rb in rewards.groupby("block") if len(rewards) else []:
        exp = float(exposure.loc[exposure.block == block, "aqueous_defect_exposure_ps"].iloc[0])
        rate = len(rb) / exp if exp else np.nan
        rate_by_block[int(block)] = rate
        cb = correlations[correlations.block == block].sort_values("k")
        for K in range(kmax + 1):
            selected = cb[cb.k <= K]
            if not len(selected) or not np.any(selected.k == 0):
                continue
            zero = selected[selected.k == 0].iloc[0]
            tail = selected[selected.k > 0]
            dtotal = rate / 6.0 * (zero.G_total_A2 + 2.0 * tail.G_total_A2.sum())
            dveh = rate / 6.0 * (zero.G_vehicular_A2 + 2.0 * tail.G_vehicular_A2.sum())
            dstr = rate / 6.0 * (zero.G_structural_A2 + 2.0 * tail.G_structural_A2.sum())
            dcross = rate / 3.0 * (zero.G_cross_sv_A2
                                   + tail.G_cross_sv_A2.sum() + tail.G_cross_vs_A2.sum())
            corr_diff_rows.append({
                "block": int(block), "K": K, "pair_rate_per_defect_ps": rate,
                "D_total_A2_ps": dtotal, "D_vehicular_A2_ps": dveh,
                "D_structural_A2_ps": dstr, "D_cross_A2_ps": dcross,
                "budget_residual_A2_ps": dtotal - dveh - dstr - dcross,
            })
        tr = transport[transport.block == block].iloc[0]
        g0 = float(rb.g_str2_A2.mean())
        d0pair = rate * g0 / 6.0
        eta_intra = d0pair / tr.D0_raw_A2_ps if tr.D0_raw_A2_ps else np.nan
        eta_inter = tr.D_structural_A2_ps / d0pair if d0pair else np.nan
        factor_rows.append({
            "block": int(block), "n_pair_rewards": len(rb),
            "pair_rate_per_defect_ps": rate, "mean_pair_gstr2_A2": g0,
            "D0_pair_A2_ps": d0pair,
            "eta_intra": eta_intra, "eta_inter": eta_inter,
            "factorization_product": eta_intra * eta_inter,
        })
    corr_diff = pd.DataFrame(corr_diff_rows, columns=[
        "block", "K", "pair_rate_per_defect_ps", "D_total_A2_ps",
        "D_vehicular_A2_ps", "D_structural_A2_ps", "D_cross_A2_ps",
        "budget_residual_A2_ps",
    ])
    corr_diff.to_csv(out / "AEM_pair_correlation_diffusion_blocks.csv", index=False)
    pd.DataFrame(factor_rows, columns=[
        "block", "n_pair_rewards", "pair_rate_per_defect_ps", "mean_pair_gstr2_A2",
        "D0_pair_A2_ps", "eta_intra", "eta_inter", "factorization_product",
    ]).to_csv(out / "AEM_pair_factorization_blocks.csv", index=False)
    boundary = boundary_window_table(rewards, rate_by_block, min(kmax, int(cfg.get("boundary_kmax", 20))))
    boundary.to_csv(out / "AEM_pair_boundary_msd.csv", index=False)
    if len(boundary):
        boundary[boundary.K == boundary.K.max()][
            ["block", "K", "component", "samples", "D_boundary_A2_ps", "closure_A2"]
        ].to_csv(out / "AEM_pair_boundary_diffusion_blocks.csv", index=False)
    else:
        pd.DataFrame(columns=["block", "K", "component", "samples",
                              "D_boundary_A2_ps", "closure_A2"]).to_csv(
                                  out / "AEM_pair_boundary_diffusion_blocks.csv", index=False)

    # Fate-conditioned internal/terminal geometry and pathway-integrated memory.
    geometry_rows = []
    classified = rewards[rewards.pair_fate.isin(FATES)]
    for (block, fate), group in classified.groupby(["block", "pair_fate"]):
        internal = group[vector_columns("g_internal")].to_numpy(float)
        terminal = group[vector_columns("g_terminal")].to_numpy(float)
        denom = np.linalg.norm(internal, axis=1) * np.linalg.norm(terminal, axis=1)
        cosine = np.divide(np.einsum("ij,ij->i", internal, terminal), denom,
                           out=np.full(len(group), np.nan), where=denom > 0)
        finite_cosine = cosine[np.isfinite(cosine)]
        geometry_rows.append({
            "block": int(block), "pair_fate": fate, "n": len(group),
            "mean_internal2_A2": float(group.g_internal2_A2.mean()),
            "mean_terminal2_A2": float(group.g_terminal2_A2.mean()),
            "mean_internal_terminal_cross_A2": float(group.g_internal_terminal_cross_A2.mean()),
            "mean_cos_internal_terminal": float(np.mean(finite_cosine)) if len(finite_cosine) else np.nan,
            "mean_gstr2_A2": float(group.g_str2_A2.mean()),
        })
    pd.DataFrame(geometry_rows, columns=[
        "block", "pair_fate", "n", "mean_internal2_A2", "mean_terminal2_A2",
        "mean_internal_terminal_cross_A2", "mean_cos_internal_terminal",
        "mean_gstr2_A2",
    ]).to_csv(out / "AEM_pair_fate_geometry_blocks.csv", index=False)
    integrated_pathways = []
    if len(pathways):
        for (block, left, right), group in pathways.groupby(["block", "fate_left", "fate_right"]):
            group = group.sort_values("k")
            zero = group[group.k == 0].G_A2.sum()
            tail = group[group.k > 0].G_A2.sum()
            rate = rate_by_block.get(int(block), np.nan)
            factor = 1.0 if left == right else 1.0
            integrated_pathways.append({
                "block": int(block), "fate_left": left, "fate_right": right,
                "K": int(group.k.max()), "correlation_sum_A2": zero + 2.0 * tail,
                "D_pathway_A2_ps": rate * (zero + 2.0 * tail) / 6.0 * factor,
            })
    pd.DataFrame(integrated_pathways, columns=[
        "block", "fate_left", "fate_right", "K", "correlation_sum_A2",
        "D_pathway_A2_ps",
    ]).to_csv(out / "AEM_pair_cross_pathway_blocks.csv", index=False)

    # Raw-event directional memory for direct comparison with pair renewal.
    raw_memory = []
    aq = raw[(raw.event_type == "aq_to_aq") & (raw.analysis_block >= 0)].copy()
    for block, rb in aq.groupby("analysis_block"):
        sequences = [g for _, g in rb.sort_values("frame").groupby(["segment", "walker", "epoch"])]
        for lag in range(kmax + 1):
            dots = []
            for group in sequences:
                vectors = group[["dstr_x_A", "dstr_y_A", "dstr_z_A"]].to_numpy(float)
                if len(vectors) <= lag:
                    continue
                dots.extend(np.einsum("ij,ij->i", vectors if lag == 0 else vectors[:-lag],
                                      vectors if lag == 0 else vectors[lag:]))
            raw_memory.append({"block": int(block), "k": lag, "samples": len(dots),
                               "Graw_A2": float(np.mean(dots)) if dots else np.nan})
    pd.DataFrame(raw_memory, columns=[
        "block", "k", "samples", "Graw_A2",
    ]).to_csv(out / "AEM_raw_directional_memory_blocks.csv", index=False)

    pair_events, null_events = process_environment(
        out, episodes, rewards, frame_block, cfg
    )
    reblocking_summary(transport, topology, cfg).to_csv(
        out / "AEM_uncertainty_reblocking_summary.csv", index=False
    )
    return {
        "pair_episodes": len(episodes), "pair_rewards": len(rewards),
        "classified_pair_rewards": int(np.sum(rewards.pair_fate.isin(FATES))),
        "environment_pair_events": len(pair_events),
        "environment_null_rows": len(null_events),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--output-root", type=Path)
    args = ap.parse_args()
    cfg = load_config(args.config.resolve())
    out = (args.output_root or Path(cfg["output_root"])).resolve()
    cache = out / "AEM_calculator_cache.h5"
    raw_path = out / "AEM_raw_events.csv.gz"
    dt_ps = float(cfg["saved_dt_fs"]) / 1000.0
    block_ps = float(cfg["block_ps"])
    commit_frames = int(round(float(cfg["commitment_ps"]) / dt_ps))

    with h5py.File(cache, "r") as h5:
        step = h5["frames/step"][:]
        segment_id = h5["frames/segment_id"][:].astype(int)
        segment_frame = h5["frames/segment_frame"][:].astype(int)
        n_aq = h5["frames/n_aq"][:].astype(int)
        n_mem = h5["frames/n_mem"][:].astype(int)
        ledger = h5["frames/ledger"][:].astype(int)
        site = h5["walkers/site_atom"][:].astype(int)
        active = h5["walkers/active_aqueous"][:].astype(bool)
        epoch = h5["walkers/epoch"][:].astype(int)
        rtot = h5["walkers/Rtot_A"][:].astype(float)
        rveh = h5["walkers/Rveh_A"][:].astype(float)
        rstr = h5["walkers/Rstr_A"][:].astype(float)
    frames, nwalkers = active.shape
    raw = pd.read_csv(raw_path, compression="gzip")

    # Blocks never cross a physical restart segment. Tail frames stay in the
    # cache and in censored survival estimates, but are excluded from block CI.
    frame_block, blocks, terminal_partial_frames = frame_blocks(
        segment_id, dt_ps, block_ps
    )
    complete_blocks = len(blocks)
    raw["analysis_block"] = [frame_block[int(f)] if 0 <= int(f) < frames else -1 for f in raw.frame]

    exposure_rows = []
    for b, sid, sb, lo, hi in blocks:
        exposure_rows.append({
            "block": b, "segment": sid, "segment_block": sb,
            "frame_start": lo, "frame_stop_exclusive": hi,
            "time_start_ps": sb * block_ps, "time_stop_ps": (sb + 1) * block_ps,
            "duration_ps": (hi - lo) * dt_ps,
            "aqueous_defect_exposure_ps": float(np.sum(n_aq[lo:hi]) * dt_ps),
            "mean_n_aq": float(np.mean(n_aq[lo:hi])),
            "mean_n_mem": float(np.mean(n_mem[lo:hi])),
        })
    exposure = pd.DataFrame(exposure_rows)
    exposure.to_csv(out / "AEM_block_exposure.csv", index=False)

    # Commitment classification: the same walker and epoch must remain defined.
    committed = []
    for row in raw.itertuples(index=False):
        if row.event_type != "aq_to_aq":
            continue
        target = int(row.frame) + commit_frames
        if target >= frames:
            fate = "right_censored"
        elif segment_id[target] != int(row.segment):
            fate = "segment_censored"
        elif not active[target, int(row.walker)] or epoch[target, int(row.walker)] != int(row.epoch):
            fate = "membrane_censored"
        else:
            final_site = int(site[target, int(row.walker)])
            if final_site == int(row.old_site_atom):
                fate = "backhop"
            elif final_site == int(row.new_site_atom):
                fate = "single"
            else:
                fate = "forward"
        record = row._asdict()
        record["commitment_frame"] = target
        record["commitment_fate"] = fate
        committed.append(record)
    committed_df = pd.DataFrame(committed)
    if committed_df.empty:
        committed_df = pd.DataFrame(columns=list(raw.columns) + ["commitment_frame", "commitment_fate"])
    committed_df.to_csv(out / "AEM_committed_events.csv.gz", index=False, compression="gzip")

    # Exposure-normalized, population-aware MSDs. Intervals crossing an inactive
    # period or an identity epoch boundary are excluded, never zero-filled.
    msd_rows = []
    lag_frames = sorted({int(round(float(x) / dt_ps)) for x in cfg["lags_ps"]})
    for b, sid, sb, lo, hi in blocks:
        for lag in lag_frames:
            if lag <= 0 or lo + lag >= hi:
                continue
            a = slice(lo, hi - lag)
            z = slice(lo + lag, hi)
            valid = active[a] & active[z] & (epoch[a] == epoch[z])
            count = int(np.sum(valid))
            values = {"total": np.nan, "vehicular": np.nan, "structural": np.nan, "cross": np.nan}
            if count:
                dv = rveh[z] - rveh[a]
                ds = rstr[z] - rstr[a]
                dr = rtot[z] - rtot[a]
                values = {
                    "total": float(np.mean(np.sum(dr[valid] ** 2, axis=1))),
                    "vehicular": float(np.mean(np.sum(dv[valid] ** 2, axis=1))),
                    "structural": float(np.mean(np.sum(ds[valid] ** 2, axis=1))),
                    "cross": float(np.mean(2.0 * np.sum(dv[valid] * ds[valid], axis=1))),
                }
            msd_rows.append({"block": b, "segment": sid, "segment_block": sb,
                             "lag_ps": lag * dt_ps, "samples": count, **values})
    msd = pd.DataFrame(msd_rows, columns=["block", "segment", "segment_block", "lag_ps", "samples", "total", "vehicular", "structural", "cross"])
    msd.to_csv(out / "AEM_transport_msd.csv", index=False)

    transport_rows = []
    fit0, fit1 = map(float, cfg["fit_window_ps"])
    for b, sid, sb, lo, hi in blocks:
        x = msd[(msd.block == b) & msd.lag_ps.between(fit0, fit1)]
        ds = {name: slope(x.lag_ps.to_numpy(), x[name].to_numpy()) / 6.0 for name in ["total", "vehicular", "structural", "cross"]}
        ev = raw[(raw.event_type == "aq_to_aq") & (raw.analysis_block == b)]
        exp = float(exposure.loc[exposure.block == b, "aqueous_defect_exposure_ps"].iloc[0])
        gamma = len(ev) / exp if exp else np.nan
        jump2 = float(ev.dstr2_A2.mean()) if len(ev) else np.nan
        d0 = gamma * jump2 / 6.0 if len(ev) else np.nan
        transport_rows.append({
            "block": b, "segment": sid, "segment_block": sb,
            "exposure_ps": exp, "n_raw_hops": len(ev),
            "raw_hop_rate_per_defect_ps": gamma, "mean_jump2_A2": jump2,
            "D0_raw_A2_ps": d0, "D_total_A2_ps": ds["total"],
            "D_vehicular_A2_ps": ds["vehicular"], "D_structural_A2_ps": ds["structural"],
            "D_cross_A2_ps": ds["cross"],
            "f_eff_raw": ds["structural"] / d0 if d0 and np.isfinite(d0) else np.nan,
        })
    transport_columns = ["block", "segment", "segment_block", "exposure_ps", "n_raw_hops", "raw_hop_rate_per_defect_ps",
                         "mean_jump2_A2", "D0_raw_A2_ps", "D_total_A2_ps", "D_vehicular_A2_ps",
                         "D_structural_A2_ps", "D_cross_A2_ps", "f_eff_raw"]
    transport = pd.DataFrame(transport_rows, columns=transport_columns)
    transport.to_csv(out / "AEM_transport_blocks.csv", index=False)

    v04 = finish_v04(
        out, cfg, raw, exposure, transport, frame_block, blocks, dt_ps,
        segment_id, active, epoch, rtot, rveh, rstr,
    )
    fate_counts = committed_df["commitment_fate"].value_counts().to_dict()
    resolved_committed = int(sum(fate_counts.get(x, 0) for x in ("single", "backhop", "forward")))
    diagnostics = {
        "version": VERSION, "frames": frames, "complete_blocks": complete_blocks,
        "raw_events": len(raw), "classified_aqueous_events": len(committed_df),
        "resolved_committed_events": resolved_committed,
        "commitment_fate_counts": fate_counts,
        "segments": int(len(np.unique(segment_id))),
        "segment_frame_counts": {
            str(int(s)): int(np.sum(segment_id == s)) for s in np.unique(segment_id)
        },
        "terminal_partial_frames": terminal_partial_frames,
        "trajectory_reopened": False,
        **v04,
    }
    (out / "AEM_postprocess_diagnostics.json").write_text(
        json.dumps(diagnostics, indent=2, sort_keys=True) + "\n"
    )
    print(json.dumps(diagnostics, indent=2, sort_keys=True))
    return


if __name__ == "__main__":
    main()
