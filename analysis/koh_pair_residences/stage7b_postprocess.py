#!/usr/bin/env python3
"""
stage7b_postprocess.py — STAGE 7b: aggregate the transfer-pair coarse graining.

Produces the four primary tests requested for the dimer/edge hypothesis:

  1. raw_per_pair_episode
  2. mean_pair_residence_ps
  3. P_exit_destination  = P({A,B}->{B,C}) relative to entry A->B
  4. C1_edge/C0_edge     = directional memory after same-edge rattling is removed

When --stage1-dir is supplied, test 4 is compared directly with the locked raw
jump C1/C0 from Stage 1.

Outputs
-------
postprocessed/stage7_four_tests.csv
postprocessed/stage7_pair_summary.csv
postprocessed/stage7_edge_memory.csv
postprocessed/stage7_raw_vs_edge_memory.csv
postprocessed/stage7_endpoint_changes.csv
postprocessed/stage7_diagnostics.csv
postprocessed/STAGE7_READ_FIRST.txt

Optional figures
----------------
stage7_four_tests.pdf
stage7_edge_memory.pdf
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "koh_events"))
import definitions as D  # noqa: E402


def read_parts(indir: Path, filename: str) -> pd.DataFrame:
    parts = []
    for system in D.SYSTEM_ORDER:
        p = indir / system / filename
        if p.exists():
            parts.append(pd.read_csv(p))
    if not parts:
        raise FileNotFoundError(f"No {filename} found under {indir}/<system>/")
    return pd.concat(parts, ignore_index=True)


def aggregate_pair_blocks(blocks: pd.DataFrame) -> pd.DataFrame:
    cols = [
        "raw_per_pair_episode",
        "mean_internal_same_edge",
        "fraction_single_raw_episode",
        "mean_pair_residence_ps",
        "median_pair_residence_ps",
        "p90_pair_residence_ps",
        "mean_active_span_ps",
        "mean_quiet_to_escape_ps",
        "P_exit_destination",
        "P_exit_origin",
        "edge_renewal_rate_per_OH_ps",
        "n_pair_episodes",
        "n_raw_in_pair_episodes",
        "n_exit_classifiable",
        "n_edge_renewals",
    ]
    use = [c for c in cols if c in blocks.columns]
    return D.order_by_system(
        D.across_blocks(blocks, ["system", "c_M"], use)
    )


def aggregate_edge_memory(corr: pd.DataFrame) -> pd.DataFrame:
    cols = [
        "Ck_edge", "C0_edge", "Ck_over_C0_edge",
        "mean_cos_edge", "P_edge_forward", "P_edge_backward",
        "n_pairs",
    ]
    use = [c for c in cols if c in corr.columns]
    return D.order_by_system(
        D.across_blocks(corr, ["system", "c_M", "k"], use)
    )


def stage1_raw_memory(stage1_dir: Optional[Path]) -> pd.DataFrame:
    if stage1_dir is None:
        return pd.DataFrame()
    p = stage1_dir / "postprocessed" / "stage1_jump_autocorrelation.csv"
    if not p.exists():
        raise FileNotFoundError(p)
    d = pd.read_csv(p)
    d = d[pd.to_numeric(d["k"], errors="coerce") == 1].copy()
    keep = [
        c for c in [
            "system", "c_M", "Ck_over_C0_mean", "Ck_over_C0_sem",
            "n_blocks", "n_pairs_total"
        ] if c in d.columns
    ]
    d = d[keep].rename(columns={
        "Ck_over_C0_mean": "C1_raw_over_C0",
        "Ck_over_C0_sem": "C1_raw_over_C0_sem",
    })
    return D.order_by_system(d)


def four_tests(pair: pd.DataFrame, edge: pd.DataFrame,
               raw: pd.DataFrame) -> pd.DataFrame:
    k1 = edge[edge["k"].astype(int) == 1].copy()
    keep = [
        "system", "c_M",
        "Ck_over_C0_edge_mean", "Ck_over_C0_edge_sem",
        "mean_cos_edge_mean", "mean_cos_edge_sem",
        "P_edge_forward_mean", "P_edge_forward_sem",
        "P_edge_backward_mean", "P_edge_backward_sem",
        "n_blocks",
    ]
    keep = [c for c in keep if c in k1.columns]
    k1 = k1[keep].rename(columns={
        "Ck_over_C0_edge_mean": "C1_edge_over_C0",
        "Ck_over_C0_edge_sem": "C1_edge_over_C0_sem",
        "n_blocks": "n_blocks_edge",
    })

    cols = [
        "system", "c_M",
        "raw_per_pair_episode_mean", "raw_per_pair_episode_sem",
        "mean_pair_residence_ps_mean", "mean_pair_residence_ps_sem",
        "P_exit_destination_mean", "P_exit_destination_sem",
        "edge_renewal_rate_per_OH_ps_mean", "edge_renewal_rate_per_OH_ps_sem",
        "fraction_single_raw_episode_mean", "fraction_single_raw_episode_sem",
        "n_blocks",
    ]
    p = pair[[c for c in cols if c in pair.columns]].copy()
    p = p.rename(columns={"n_blocks": "n_blocks_pair"})
    out = p.merge(k1, on=["system", "c_M"], how="outer")
    if not raw.empty:
        out = out.merge(raw, on=["system", "c_M"], how="left")
        if {"C1_edge_over_C0", "C1_raw_over_C0"}.issubset(out.columns):
            out["C1_edge_minus_raw"] = (
                out["C1_edge_over_C0"] - out["C1_raw_over_C0"]
            )
            out["anti_persistence_retained_fraction"] = np.where(
                np.abs(out["C1_raw_over_C0"]) > 0,
                np.abs(out["C1_edge_over_C0"]) / np.abs(out["C1_raw_over_C0"]),
                np.nan,
            )
    return D.order_by_system(out)


def endpoint_changes(four: pd.DataFrame) -> pd.DataFrame:
    if four.empty:
        return pd.DataFrame()
    s = four.sort_values("c_M")
    lo, hi = s.iloc[0], s.iloc[-1]
    rows = []
    tests = [
        ("raw_per_pair_episode_mean", "raw exchanges per pair episode", "ratio"),
        ("mean_pair_residence_ps_mean", "pair residence time", "ratio"),
        ("P_exit_destination_mean", "destination-side escape probability", "difference"),
        ("C1_edge_over_C0", "edge-renewal C1/C0", "difference"),
    ]
    for col, label, mode in tests:
        if col not in four.columns:
            continue
        a, b = float(lo[col]), float(hi[col])
        rows.append({
            "test": label,
            "low_c_M": float(lo["c_M"]),
            "high_c_M": float(hi["c_M"]),
            "low_value": a,
            "high_value": b,
            "high_minus_low": b - a,
            "high_over_low": (b / a if mode == "ratio" and a != 0 else np.nan),
            "percent_change": (
                100.0 * (b - a) / abs(a) if a != 0 else np.nan
            ),
        })
    return pd.DataFrame(rows)


def diagnostic_summary(diag: pd.DataFrame) -> Dict[str, object]:
    checks = [
        "event_accounting_ok", "episodes_not_more_than_events_ok",
        "renewal_count_ok", "walker_continuity_ok", "strict_time_order_ok",
        "same_edge_alternation_ok", "edge_renewal_shared_site_ok",
        "exit_side_parity_ok",
    ]
    result = {
        "status": "PASS",
        "systems": list(diag["system"].astype(str)),
        "checks": {},
    }
    for c in checks:
        if c not in diag.columns:
            result["checks"][c] = "MISSING"
            result["status"] = "FAIL"
        else:
            ok = bool(np.all(pd.to_numeric(diag[c], errors="coerce") == 1))
            result["checks"][c] = "PASS" if ok else "FAIL"
            if not ok:
                result["status"] = "FAIL"
    return result


def write_read_first(path: Path, four: pd.DataFrame,
                     endpoints: pd.DataFrame,
                     diag_summary: Dict[str, object]) -> None:
    lines = [
        "STAGE 7 — READ FIRST",
        "====================",
        "",
        "Operational state: unordered oxygen transfer edge {A,B}.",
        "This coarse graining does NOT replace the locked hydroxide self coordinate.",
        "",
        f"Validation: {diag_summary['status']}",
        "",
        "FOUR PRIMARY TESTS",
        "------------------",
    ]
    show = [
        c for c in [
            "c_M",
            "raw_per_pair_episode_mean",
            "mean_pair_residence_ps_mean",
            "P_exit_destination_mean",
            "C1_raw_over_C0",
            "C1_edge_over_C0",
            "C1_edge_minus_raw",
        ] if c in four.columns
    ]
    lines.append(four[show].to_string(index=False))
    lines.extend(["", "ENDPOINT CHANGES", "----------------"])
    lines.append(endpoints.to_string(index=False) if not endpoints.empty else "not available")
    lines.extend([
        "",
        "INTERPRETATION GUIDE",
        "--------------------",
        "Test 1 rising with concentration: more raw exchange is trapped inside one pair.",
        "Test 2 rising: the active pair persists longer before edge renewal.",
        "Test 3 falling: escape increasingly returns through the episode-entry origin side.",
        "Test 4:",
        "  |C1_edge/C0| << |C1_raw/C0|  -> much anti-persistence was intra-pair rattling.",
        "  |C1_edge/C0| remains large    -> directional memory survives beyond the pair.",
        "",
        "Do NOT call P_exit_destination the 1 ps forward fate; it is an edge-exit/parity observable.",
        "Do NOT call the edge-renewal vector a dimer-centre displacement.",
    ])
    path.write_text("\n".join(lines) + "\n")


def make_plots(figdir: Path, four: pd.DataFrame, edge: pd.DataFrame) -> None:
    import matplotlib.pyplot as plt

    figdir.mkdir(parents=True, exist_ok=True)
    x = four["c_M"].to_numpy(dtype=float)

    fig, ax = plt.subplots(2, 2, figsize=(9.0, 7.0))
    ax = ax.ravel()

    ax[0].errorbar(
        x, four["raw_per_pair_episode_mean"],
        yerr=four.get("raw_per_pair_episode_sem"), marker="o", capsize=2
    )
    ax[0].set_xscale("log")
    ax[0].set_xlabel("KOH concentration / M")
    ax[0].set_ylabel("raw exchanges / pair episode")

    ax[1].errorbar(
        x, four["mean_pair_residence_ps_mean"],
        yerr=four.get("mean_pair_residence_ps_sem"), marker="o", capsize=2
    )
    ax[1].set_xscale("log")
    ax[1].set_xlabel("KOH concentration / M")
    ax[1].set_ylabel(r"$\langle\tau_{\rm pair}\rangle$ / ps")

    ax[2].errorbar(
        x, four["P_exit_destination_mean"],
        yerr=four.get("P_exit_destination_sem"), marker="o", capsize=2
    )
    ax[2].axhline(0.5, linestyle="--", linewidth=1)
    ax[2].set_xscale("log")
    ax[2].set_xlabel("KOH concentration / M")
    ax[2].set_ylabel(r"$P(\{A,B\}\rightarrow\{B,C\})$")

    if "C1_raw_over_C0" in four:
        ax[3].errorbar(
            x, four["C1_raw_over_C0"],
            yerr=four.get("C1_raw_over_C0_sem"), marker="o", capsize=2,
            label="raw jumps"
        )
    ax[3].errorbar(
        x, four["C1_edge_over_C0"],
        yerr=four.get("C1_edge_over_C0_sem"), marker="s", capsize=2,
        label="edge renewals"
    )
    ax[3].axhline(0.0, linewidth=1)
    ax[3].set_xscale("log")
    ax[3].set_xlabel("KOH concentration / M")
    ax[3].set_ylabel(r"$C_1/C_0$")
    ax[3].legend(frameon=False)

    fig.tight_layout()
    fig.savefig(figdir / "stage7_four_tests.pdf")
    fig.savefig(figdir / "stage7_four_tests.png", dpi=220)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.0, 4.5))
    for (system, c_M), g in edge.groupby(["system", "c_M"], sort=False):
        g = g.sort_values("k")
        ax.plot(g["k"], g["Ck_over_C0_edge_mean"], marker="o",
                markersize=3, label=f"{c_M:g} M")
    ax.axhline(0.0, linewidth=1)
    ax.set_xlabel("edge-renewal lag $k$")
    ax.set_ylabel(r"$C_k^{\rm edge}/C_0^{\rm edge}$")
    ax.legend(frameon=False, ncol=2)
    fig.tight_layout()
    fig.savefig(figdir / "stage7_edge_memory.pdf")
    fig.savefig(figdir / "stage7_edge_memory.png", dpi=220)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Stage 7b: postprocess unordered transfer-pair coarse graining.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("--indir", type=Path, required=True,
                    help="Resolved Stage 7 variant directory, e.g. .../stage7_dimer/canonical")
    ap.add_argument("--stage1-dir", type=Path, default=None,
                    help="Resolved locked Stage 1 variant directory")
    ap.add_argument("--outdir", type=Path, default=None)
    ap.add_argument("--figdir", type=Path, default=None)
    ap.add_argument("--make-plots", action="store_true")
    args = ap.parse_args()

    indir = args.indir.resolve()
    outdir = (args.outdir or indir / "postprocessed").resolve()
    outdir.mkdir(parents=True, exist_ok=True)

    blocks = read_parts(indir, "stage7_pair_blocks.csv")
    corr = read_parts(indir, "stage7_edgecorr_blocks.csv")
    diag = read_parts(indir, "stage7_diagnostics.csv")

    pair = aggregate_pair_blocks(blocks)
    edge = aggregate_edge_memory(corr)
    raw = stage1_raw_memory(args.stage1_dir.resolve() if args.stage1_dir else None)
    four = four_tests(pair, edge, raw)
    endpoints = endpoint_changes(four)
    dsum = diagnostic_summary(diag)

    pair.to_csv(outdir / "stage7_pair_summary.csv", index=False)
    edge.to_csv(outdir / "stage7_edge_memory.csv", index=False)
    four.to_csv(outdir / "stage7_four_tests.csv", index=False)
    endpoints.to_csv(outdir / "stage7_endpoint_changes.csv", index=False)

    raw_vs_edge_cols = [
        c for c in [
            "system", "c_M",
            "C1_raw_over_C0", "C1_raw_over_C0_sem",
            "C1_edge_over_C0", "C1_edge_over_C0_sem",
            "C1_edge_minus_raw", "anti_persistence_retained_fraction",
        ] if c in four.columns
    ]
    if raw_vs_edge_cols:
        four[raw_vs_edge_cols].to_csv(
            outdir / "stage7_raw_vs_edge_memory.csv", index=False
        )

    diag.to_csv(outdir / "stage7_diagnostics.csv", index=False)
    with open(outdir / "stage7_validation.json", "w") as fh:
        json.dump(dsum, fh, indent=2)
    write_read_first(outdir / "STAGE7_READ_FIRST.txt", four, endpoints, dsum)

    if dsum["status"] != "PASS":
        raise SystemExit(
            "Stage 7 diagnostics failed. Read stage7_validation.json before interpreting results."
        )

    if args.make_plots:
        make_plots(args.figdir or outdir / "figures", four, edge)

    show = [
        c for c in [
            "system", "c_M",
            "raw_per_pair_episode_mean", "raw_per_pair_episode_sem",
            "mean_pair_residence_ps_mean", "mean_pair_residence_ps_sem",
            "P_exit_destination_mean", "P_exit_destination_sem",
            "C1_raw_over_C0", "C1_edge_over_C0", "C1_edge_minus_raw",
        ] if c in four.columns
    ]
    print("#" * 92)
    print("STAGE 7b — FOUR-TEST SUMMARY")
    print("#" * 92)
    print(four[show].to_string(index=False))
    print("\nEndpoint changes")
    print(endpoints.to_string(index=False))
    print(f"\nValidation: {dsum['status']}")
    print(f"Output    : {outdir}")


if __name__ == "__main__":
    main()
