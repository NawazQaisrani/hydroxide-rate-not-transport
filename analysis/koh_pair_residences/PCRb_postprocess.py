#!/usr/bin/env python3
"""Block-first pair-residence D_cross decomposition.

The finite-event-lag estimator uses the same renewal-rate convention as the
validated P2U representation-invariance analysis. For every complete 1 ns
block,

    D_cross(K) = Gamma_pair/3 * [H_0 + sum_{k=1}^K(H_k^vs + H_k^sv)].

The structural pair reward is split exactly into an internal-pair vector a_m
and a terminal escape vector g_m. Every ordered term containing g_m is assigned
to the fate of that structural reward, giving the exact four-channel partition

    within_pair + onward + branch_back + exact_return = total.

Finite-K sums are mechanistic diagnostics. They do not replace the independent
physical-time diffusion fit.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

import numpy as np
import pandas as pd

try:
    from scipy.stats import t as student_t
except Exception:  # pragma: no cover
    student_t = None


SYSTEMS = ("1koh", "2koh", "4koh", "10koh", "18koh", "25koh")
CATS = ("within_pair", "escape", "total")
FATES = ("onward", "branch_back", "exact_return")
PATHWAYS = ("within_pair", *FATES)
SYSTEM_N_OH = {"1koh": 1, "2koh": 2, "4koh": 4,
               "10koh": 10, "18koh": 18, "25koh": 25}


def finite(x: Iterable[float]) -> np.ndarray:
    a = np.asarray(list(x), dtype=float)
    return a[np.isfinite(a)]


def sem(x: Iterable[float]) -> float:
    a = finite(x)
    return float(np.std(a, ddof=1) / np.sqrt(len(a))) if len(a) > 1 else np.nan


def ci95(x: Iterable[float]) -> Tuple[float, float]:
    a = finite(x)
    if len(a) < 2:
        return np.nan, np.nan
    s = sem(a)
    crit = float(student_t.ppf(0.975, len(a) - 1)) if student_t is not None else 1.96
    mean = float(np.mean(a))
    return mean - crit * s, mean + crit * s


def one_sided_p_less_than_zero(x: Iterable[float]) -> float:
    a = finite(x)
    if len(a) < 2 or student_t is None:
        return np.nan
    sd = float(np.std(a, ddof=1))
    if sd == 0:
        return 0.0 if float(np.mean(a)) < 0 else 1.0
    statistic = float(np.mean(a)) / (sd / np.sqrt(len(a)))
    return float(student_t.cdf(statistic, len(a) - 1))


def paired_bootstrap_ratio(local: np.ndarray, memory: np.ndarray,
                           samples: int, seed: int) -> Tuple[float, float]:
    """Percentile interval for mean(local)/abs(mean(memory)); blocks stay paired."""
    local = np.asarray(local, float)
    memory = np.asarray(memory, float)
    if len(local) < 2 or len(local) != len(memory) or samples < 100:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(local), size=(samples, len(local)))
    numerator = local[idx].mean(axis=1)
    denominator = np.abs(memory[idx].mean(axis=1))
    ratio = numerator / np.where(denominator > 0, denominator, np.nan)
    ratio = ratio[np.isfinite(ratio)]
    if not len(ratio):
        return np.nan, np.nan
    return float(np.quantile(ratio, 0.025)), float(np.quantile(ratio, 0.975))


def vectors(g: pd.DataFrame, prefix: str) -> np.ndarray:
    return g[[f"{prefix}_{axis}_A" for axis in "xyz"]].to_numpy(float)


def split_sequences(g: pd.DataFrame) -> List[pd.DataFrame]:
    seqs: List[pd.DataFrame] = []
    for _walker, q in g.groupby("block_walker", sort=False):
        q = q.sort_values("residence_index")
        idx = q.residence_index.to_numpy(int)
        cuts = np.where(np.diff(idx) != 1)[0] + 1
        for ids in np.split(np.arange(len(q)), cuts):
            if len(ids):
                seqs.append(q.iloc[ids].copy())
    return seqs


def arrays(q: pd.DataFrame):
    return (vectors(q, "v"), vectors(q, "a"), vectors(q, "g"),
            vectors(q, "s"), q.terminal_fate.astype(str).to_numpy())


def block_analysis(g: pd.DataFrame, kmax: int, n_oh: int, block_ps: float):
    """Return unbiased finite-k kernels and exact block endpoint partitions."""
    g = g.sort_values(["block_walker", "residence_index"])
    seqs = split_sequences(g)
    n_rewards = int(sum(len(q) for q in seqs))
    exposure_ps = float(n_oh) * float(block_ps)
    covered_ps = float(g.duration_ps.sum())
    if n_rewards <= 0 or exposure_ps <= 0:
        raise RuntimeError("nonpositive pair count or exposure")
    gamma = n_rewards / exposure_ps

    kernels: List[Dict[str, object]] = []
    pathways: List[Dict[str, object]] = []
    fate0: List[Dict[str, object]] = []
    fate1: List[Dict[str, object]] = []

    for k in range(kmax + 1):
        cat_sum = {c: 0.0 for c in CATS}
        path_sum = {p: 0.0 for p in PATHWAYS}
        count = 0
        for q in seqs:
            n = len(q)
            if k >= n:
                continue
            v, a, esc, _total, fate = arrays(q)
            if k == 0:
                za = 2.0 * np.einsum("ij,ij->i", v, a)
                zg = 2.0 * np.einsum("ij,ij->i", v, esc)
                count += n
                cat_sum["within_pair"] += float(za.sum())
                cat_sum["escape"] += float(zg.sum())
                cat_sum["total"] += float((za + zg).sum())
                path_sum["within_pair"] += float(za.sum())
                for f in FATES:
                    path_sum[f] += float(zg[fate == f].sum())
            else:
                za = 2.0 * (
                    np.einsum("ij,ij->i", v[:-k], a[k:])
                    + np.einsum("ij,ij->i", v[k:], a[:-k])
                )
                zg_forward = 2.0 * np.einsum("ij,ij->i", v[:-k], esc[k:])
                zg_reverse = 2.0 * np.einsum("ij,ij->i", v[k:], esc[:-k])
                zg = zg_forward + zg_reverse
                count += n - k
                cat_sum["within_pair"] += float(za.sum())
                cat_sum["escape"] += float(zg.sum())
                cat_sum["total"] += float((za + zg).sum())
                path_sum["within_pair"] += float(za.sum())
                for f in FATES:
                    path_sum[f] += float(zg_forward[fate[k:] == f].sum())
                    path_sum[f] += float(zg_reverse[fate[:-k] == f].sum())

        if count <= 0:
            continue
        for cat in CATS:
            mean_double_dot = cat_sum[cat] / count
            kernels.append({
                "event_lag": k, "category": cat, "n_pairs": count,
                "n_pair_rewards": n_rewards, "Gamma_pair_per_OH_ps": gamma,
                "kernel_double_dot_mean_A2": mean_double_dot,
                "kernel_double_dot_sum_A2": cat_sum[cat],
                "D_cross_contribution_A2_per_ps": gamma * mean_double_dot / 6.0,
                "exposure_OH_ps": exposure_ps, "covered_residence_ps": covered_ps,
                "coverage_fraction": covered_ps / exposure_ps,
            })
        for pathway in PATHWAYS:
            mean_double_dot = path_sum[pathway] / count
            pathways.append({
                "event_lag": k, "pathway": pathway, "n_pairs": count,
                "n_pair_rewards": n_rewards, "Gamma_pair_per_OH_ps": gamma,
                "kernel_double_dot_mean_A2": mean_double_dot,
                "kernel_double_dot_sum_A2": path_sum[pathway],
                "D_cross_contribution_A2_per_ps": gamma * mean_double_dot / 6.0,
                "exposure_OH_ps": exposure_ps,
            })

    for fate_name in FATES:
        q = g[g.terminal_fate == fate_name]
        for cat, prefix in (("within_pair", "a"), ("escape", "g"), ("total", "s")):
            if len(q):
                z = 2.0 * np.einsum("ij,ij->i", vectors(q, "v"), vectors(q, prefix))
            else:
                z = np.array([], dtype=float)
            fate0.append({
                "terminal_fate": fate_name, "category": cat, "n_events": len(q),
                "event_fraction": len(q) / len(g),
                "conditional_cross_double_dot_mean_A2": float(z.mean()) if len(z) else np.nan,
                "D_cross_contribution_A2_per_ps": gamma * float(z.sum()) / (6.0 * n_rewards),
                "n_pair_rewards": n_rewards, "Gamma_pair_per_OH_ps": gamma,
            })

    n_transition_pairs = int(sum(max(len(q) - 1, 0) for q in seqs))
    for source in FATES:
        for destination in FATES:
            for cat, prefix in (("within_pair", "a"), ("escape", "g"), ("total", "s")):
                selected: List[float] = []
                for q in seqs:
                    if len(q) < 2:
                        continue
                    v = vectors(q, "v")
                    s = vectors(q, prefix)
                    f = q.terminal_fate.astype(str).to_numpy()
                    z = 2.0 * (
                        np.einsum("ij,ij->i", v[:-1], s[1:])
                        + np.einsum("ij,ij->i", v[1:], s[:-1])
                    )
                    mask = (f[:-1] == source) & (f[1:] == destination)
                    selected.extend(z[mask].tolist())
                fate1.append({
                    "source_fate": source, "destination_fate": destination,
                    "category": cat, "n_pairs": len(selected),
                    "transition_fraction": (len(selected) / n_transition_pairs
                                            if n_transition_pairs else np.nan),
                    "conditional_kernel_double_dot_mean_A2": (
                        float(np.mean(selected)) if selected else np.nan),
                    "D_cross_contribution_A2_per_ps": (
                        gamma * float(np.sum(selected)) / (6.0 * n_transition_pairs)
                        if n_transition_pairs else np.nan),
                    "n_transition_pairs_all": n_transition_pairs,
                    "Gamma_pair_per_OH_ps": gamma,
                })

    endpoint_cat = {c: 0.0 for c in CATS}
    endpoint_path = {p: 0.0 for p in PATHWAYS}
    for q in seqs:
        v, a, esc, total, fate = arrays(q)
        vsum = v.sum(axis=0)
        endpoint_cat["within_pair"] += 2.0 * float(np.dot(vsum, a.sum(axis=0)))
        endpoint_cat["escape"] += 2.0 * float(np.dot(vsum, esc.sum(axis=0)))
        endpoint_cat["total"] += 2.0 * float(np.dot(vsum, total.sum(axis=0)))
        endpoint_path["within_pair"] += 2.0 * float(np.dot(vsum, a.sum(axis=0)))
        for fate_name in FATES:
            endpoint_path[fate_name] += 2.0 * float(
                np.dot(vsum, esc[fate == fate_name].sum(axis=0)))

    endpoint_cat = {k: v / (6.0 * exposure_ps) for k, v in endpoint_cat.items()}
    endpoint_path = {k: v / (6.0 * exposure_ps) for k, v in endpoint_path.items()}
    return (pd.DataFrame(kernels), pd.DataFrame(pathways),
            pd.DataFrame(fate0), pd.DataFrame(fate1), endpoint_cat, endpoint_path)


def grouped_summary(df: pd.DataFrame, values: Sequence[str], groups: Sequence[str]) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []
    for key, g in df.groupby(list(groups), dropna=False, sort=False):
        if not isinstance(key, tuple):
            key = (key,)
        row: Dict[str, object] = dict(zip(groups, key))
        row["n_blocks"] = int(g.block.nunique())
        for value in values:
            x = g[value].to_numpy(float)
            lo, hi = ci95(x)
            row[value + "_mean"] = float(np.nanmean(x))
            row[value + "_sem"] = sem(x)
            row[value + "_ci95_low"] = lo
            row[value + "_ci95_high"] = hi
        rows.append(row)
    return pd.DataFrame(rows)


def local_memory_tables(kernels: pd.DataFrame, primary_k: int,
                        bootstrap_samples: int, bootstrap_seed: int):
    rows: List[Dict[str, object]] = []
    total = kernels[kernels.category == "total"]
    for (system, c_m, block), g in total.groupby(["system", "c_M", "block"], sort=False):
        local = float(g.loc[g.event_lag == 0, "D_cross_contribution_A2_per_ps"].iloc[0])
        memory = float(g[(g.event_lag > 0) & (g.event_lag <= primary_k)]
                       .D_cross_contribution_A2_per_ps.sum())
        rows.append({
            "system": system, "c_M": c_m, "block": int(block),
            "primary_event_lag": primary_k, "Dcross_local": local,
            "Dcross_memory": memory, "Dcross_cumulative": local + memory,
            "compensation_ratio_block": (local / abs(memory) if memory != 0 else np.nan),
            "local_positive": int(local > 0), "memory_negative": int(memory < 0),
            "cumulative_negative": int(local + memory < 0),
        })
    blocks = pd.DataFrame(rows)
    summary_rows: List[Dict[str, object]] = []
    for system_index, ((system, c_m), g) in enumerate(
            blocks.groupby(["system", "c_M"], sort=False)):
        row: Dict[str, object] = {"system": system, "c_M": c_m,
                                 "primary_event_lag": primary_k, "n_blocks": len(g)}
        for column in ("Dcross_local", "Dcross_memory", "Dcross_cumulative"):
            x = g[column].to_numpy(float)
            lo, hi = ci95(x)
            row[column + "_mean"] = float(np.mean(x))
            row[column + "_sem"] = sem(x)
            row[column + "_ci95_low"] = lo
            row[column + "_ci95_high"] = hi
        row["fraction_blocks_local_positive"] = float(g.local_positive.mean())
        row["fraction_blocks_memory_negative"] = float(g.memory_negative.mean())
        row["fraction_blocks_cumulative_negative"] = float(g.cumulative_negative.mean())
        row["compensation_ratio_ratio_of_means"] = (
            row["Dcross_local_mean"] / abs(row["Dcross_memory_mean"])
            if row["Dcross_memory_mean"] != 0 else np.nan)
        ratio_low, ratio_high = paired_bootstrap_ratio(
            g.Dcross_local.to_numpy(float), g.Dcross_memory.to_numpy(float),
            bootstrap_samples, bootstrap_seed + system_index)
        row["compensation_ratio_bootstrap_ci95_low"] = ratio_low
        row["compensation_ratio_bootstrap_ci95_high"] = ratio_high
        row["paired_one_sided_p_cumulative_less_than_zero"] = one_sided_p_less_than_zero(
            g.Dcross_cumulative)
        summary_rows.append(row)
    return blocks, pd.DataFrame(summary_rows)


def pathway_primary_tables(pathway_kernel: pd.DataFrame, primary_k: int):
    use = pathway_kernel[pathway_kernel.event_lag <= primary_k]
    blocks = (use.groupby(["system", "c_M", "block", "pathway"], as_index=False)
              .D_cross_contribution_A2_per_ps.sum()
              .rename(columns={"D_cross_contribution_A2_per_ps": "Dcross_pathway"}))
    summary = grouped_summary(blocks, ["Dcross_pathway"],
                              ["system", "c_M", "pathway"])
    return blocks, summary


def lag_sensitivity(kernels: pd.DataFrame, checkpoints: Sequence[int]):
    rows: List[Dict[str, object]] = []
    total = kernels[kernels.category == "total"]
    for (system, c_m, block), g in total.groupby(["system", "c_M", "block"], sort=False):
        local = float(g.loc[g.event_lag == 0, "D_cross_contribution_A2_per_ps"].iloc[0])
        for k in checkpoints:
            memory = float(g[(g.event_lag > 0) & (g.event_lag <= k)]
                           .D_cross_contribution_A2_per_ps.sum()) if k else 0.0
            rows.append({"system": system, "c_M": c_m, "block": int(block),
                         "event_lag": int(k), "Dcross_local": local,
                         "Dcross_memory": memory, "Dcross_cumulative": local + memory})
    blocks = pd.DataFrame(rows)
    summary = grouped_summary(blocks,
                              ["Dcross_local", "Dcross_memory", "Dcross_cumulative"],
                              ["system", "c_M", "event_lag"])
    return blocks, summary


def read_p2u_comparisons(p2u_dir: Path | None, local_blocks: pd.DataFrame,
                         primary_k: int, fit_window: str):
    direct_parts = []
    corr_parts = []
    if p2u_dir is None:
        return pd.DataFrame(), pd.DataFrame()
    for system in SYSTEMS:
        fit_path = p2u_dir / system / "P2U_diffusion_blocks.csv"
        corr_path = p2u_dir / system / "P2U_pair_correlations_blocks.csv.gz"
        if fit_path.exists():
            x = pd.read_csv(fit_path)
            x = x[x.fit_window.astype(str) == str(fit_window)].copy()
            direct_parts.append(x[["system", "c_M", "block",
                                   "D_single_full_cross_A2_per_ps",
                                   "D_pair_boundary_cross_A2_per_ps"]])
        if corr_path.exists():
            x = pd.read_csv(corr_path)
            x = x[x.k.astype(int) == int(primary_k)].copy()
            corr_parts.append(x[["system", "c_M", "block",
                                 "D_cross_local_A2_per_ps",
                                 "D_cross_memory_K_A2_per_ps",
                                 "D_cross_corr_K_A2_per_ps"]])
    direct = pd.concat(direct_parts, ignore_index=True) if direct_parts else pd.DataFrame()
    corr = pd.concat(corr_parts, ignore_index=True) if corr_parts else pd.DataFrame()
    if len(direct):
        direct = local_blocks.merge(direct, on=["system", "c_M", "block"], how="inner")
        direct["PCR_minus_single_full"] = (
            direct.Dcross_cumulative - direct.D_single_full_cross_A2_per_ps)
        direct["PCR_minus_pair_boundary"] = (
            direct.Dcross_cumulative - direct.D_pair_boundary_cross_A2_per_ps)
    if len(corr):
        corr = local_blocks.merge(corr, on=["system", "c_M", "block"], how="inner")
        corr["PCR_minus_P2U_local"] = corr.Dcross_local - corr.D_cross_local_A2_per_ps
        corr["PCR_minus_P2U_memory"] = (
            corr.Dcross_memory - corr.D_cross_memory_K_A2_per_ps)
        corr["PCR_minus_P2U_cumulative"] = (
            corr.Dcross_cumulative - corr.D_cross_corr_K_A2_per_ps)
    return direct, corr


def publication_table(local_summary: pd.DataFrame, pathway_summary: pd.DataFrame) -> pd.DataFrame:
    base = local_summary.copy()
    for pathway in PATHWAYS:
        q = pathway_summary[pathway_summary.pathway == pathway][[
            "system", "c_M", "Dcross_pathway_mean", "Dcross_pathway_sem",
            "Dcross_pathway_ci95_low", "Dcross_pathway_ci95_high"]].copy()
        q = q.rename(columns={c: c.replace("Dcross_pathway", f"Dcross_{pathway}")
                              for c in q.columns if c.startswith("Dcross_pathway")})
        base = base.merge(q, on=["system", "c_M"], how="left", validate="one_to_one")
    return base


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Block-first pair-residence D_cross mechanism analysis.")
    parser.add_argument("--indir", type=Path, required=True)
    parser.add_argument("--config", type=Path,
                        default=Path(__file__).with_name("PCR_CONFIG_v0.2.json"))
    parser.add_argument("--p2u-dir", type=Path)
    args = parser.parse_args()
    cfg: Mapping[str, object] = json.loads(args.config.read_text())
    kmax = int(cfg["max_event_lag"])
    primary_k = int(cfg["primary_event_lag"])
    checkpoints = sorted(set(int(x) for x in cfg["event_lag_checkpoints"]))
    block_ps = float(cfg["complete_block_ps"])
    if not 0 < primary_k <= kmax or any(k < 0 or k > kmax for k in checkpoints):
        raise RuntimeError("invalid primary/checkpoint event lag")

    kernel_parts = []
    pathway_parts = []
    fate0_parts = []
    fate1_parts = []
    endpoint_rows = []
    endpoint_path_rows = []
    diagnostic_parts = []
    for system in SYSTEMS:
        sd = args.indir / system
        residence = pd.read_csv(sd / "PCR_residence_vectors.csv.gz")
        diagnostic = pd.read_csv(sd / "PCR_diagnostics.csv")
        diagnostic_parts.append(diagnostic)
        n_oh = int(residence.n_OH.iloc[0]) if "n_OH" in residence else SYSTEM_N_OH[system]
        for block, g in residence.groupby("block", sort=True):
            k, path, f0, f1, endpoint, endpoint_path = block_analysis(
                g, kmax, n_oh, block_ps)
            base = {"system": system, "c_M": float(g.c_M.iloc[0]), "block": int(block)}
            for table in (k, path, f0, f1):
                for key, value in base.items():
                    table[key] = value
            kernel_parts.append(k)
            pathway_parts.append(path)
            fate0_parts.append(f0)
            fate1_parts.append(f1)
            endpoint_rows.extend({**base, "category": cat,
                                  "endpoint_D_cross_A2_per_ps": value}
                                 for cat, value in endpoint.items())
            endpoint_path_rows.extend({**base, "pathway": pathway,
                                       "endpoint_D_cross_A2_per_ps": value}
                                      for pathway, value in endpoint_path.items())

    kernels = pd.concat(kernel_parts, ignore_index=True)
    pathways = pd.concat(pathway_parts, ignore_index=True)
    fate0 = pd.concat(fate0_parts, ignore_index=True)
    fate1 = pd.concat(fate1_parts, ignore_index=True)
    endpoint = pd.DataFrame(endpoint_rows)
    endpoint_path = pd.DataFrame(endpoint_path_rows)
    diagnostics = pd.concat(diagnostic_parts, ignore_index=True)
    kernels = kernels.sort_values(["system", "block", "category", "event_lag"])
    pathways = pathways.sort_values(["system", "block", "pathway", "event_lag"])
    kernels["cumulative_D_cross_A2_per_ps"] = kernels.groupby(
        ["system", "block", "category"])["D_cross_contribution_A2_per_ps"].cumsum()
    pathways["cumulative_D_cross_A2_per_ps"] = pathways.groupby(
        ["system", "block", "pathway"])["D_cross_contribution_A2_per_ps"].cumsum()

    local_blocks, local_summary = local_memory_tables(
        kernels, primary_k, int(cfg["bootstrap_samples"]), int(cfg["bootstrap_seed"]))
    pathway_blocks, pathway_summary = pathway_primary_tables(pathways, primary_k)
    sensitivity_blocks, sensitivity_summary = lag_sensitivity(kernels, checkpoints)
    direct_compare, corr_compare = read_p2u_comparisons(
        args.p2u_dir.resolve() if args.p2u_dir else None,
        local_blocks, primary_k, str(cfg["primary_time_fit_window"]))
    publication = publication_table(local_summary, pathway_summary)

    out = args.indir / "postprocessed"
    out.mkdir(parents=True, exist_ok=True)
    kernels.to_csv(out / "PCR_kernel_blocks.csv.gz", index=False, compression="gzip")
    pathways.to_csv(out / "PCR_pathway_kernel_blocks.csv.gz", index=False, compression="gzip")
    fate0.to_csv(out / "PCR_fate_zero_lag_blocks.csv", index=False)
    fate1.to_csv(out / "PCR_fate_transition_lag1_blocks.csv", index=False)
    endpoint.to_csv(out / "PCR_endpoint_blocks.csv", index=False)
    endpoint_path.to_csv(out / "PCR_pathway_endpoint_blocks.csv", index=False)
    diagnostics.to_csv(out / "PCR_diagnostics_all.csv", index=False)
    local_blocks.to_csv(out / "PCR_local_memory_blocks.csv", index=False)
    local_summary.to_csv(out / "PCR_local_memory_summary.csv", index=False)
    pathway_blocks.to_csv(out / "PCR_pathway_blocks.csv", index=False)
    pathway_summary.to_csv(out / "PCR_pathway_summary.csv", index=False)
    sensitivity_blocks.to_csv(out / "PCR_lag_sensitivity_blocks.csv", index=False)
    sensitivity_summary.to_csv(out / "PCR_lag_sensitivity_summary.csv", index=False)
    publication.to_csv(out / "PCR_PUBLICATION_TABLE.csv", index=False)
    direct_compare.to_csv(out / "PCR_vs_P2U_time_domain_blocks.csv", index=False)
    corr_compare.to_csv(out / "PCR_vs_P2U_correlation_blocks.csv", index=False)
    grouped_summary(kernels,
                    ["D_cross_contribution_A2_per_ps", "cumulative_D_cross_A2_per_ps"],
                    ["system", "c_M", "event_lag", "category"]).to_csv(
                        out / "PCR_kernel_summary.csv.gz", index=False, compression="gzip")
    grouped_summary(pathways,
                    ["D_cross_contribution_A2_per_ps", "cumulative_D_cross_A2_per_ps"],
                    ["system", "c_M", "event_lag", "pathway"]).to_csv(
                        out / "PCR_pathway_kernel_summary.csv.gz", index=False, compression="gzip")
    grouped_summary(endpoint, ["endpoint_D_cross_A2_per_ps"],
                    ["system", "c_M", "category"]).to_csv(
                        out / "PCR_endpoint_summary.csv", index=False)
    grouped_summary(endpoint_path, ["endpoint_D_cross_A2_per_ps"],
                    ["system", "c_M", "pathway"]).to_csv(
                        out / "PCR_pathway_endpoint_summary.csv", index=False)

    metadata = {
        "stage": "PCR_pair_cross", "version": cfg["version"],
        "max_event_lag": kmax, "primary_event_lag": primary_k,
        "event_lag_checkpoints": checkpoints, "block_ps": block_ps,
        "bootstrap_samples": int(cfg["bootstrap_samples"]),
        "bootstrap_seed": int(cfg["bootstrap_seed"]),
        "normalization": "Gamma_pair times unbiased mean ordered correlation at each event lag",
        "finite_k_is_mechanistic_not_asymptotic": True,
        "primary_time_fit_window": cfg["primary_time_fit_window"],
    }
    (out / "PCR_POSTPROCESS.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(publication.to_string(index=False))


if __name__ == "__main__":
    main()
