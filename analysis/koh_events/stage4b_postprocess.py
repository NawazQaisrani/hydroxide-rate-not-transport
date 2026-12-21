#!/usr/bin/env python3
"""
stage4b_postprocess.py — Stage 4 relay/network-memory postprocessing.

Primary statistical rule
------------------------
All uncertainties are obtained from complete 1 ns block records. Conditional
mechanism tests use paired high-minus-low differences within the same blocks.
Event-weighted pooled means are emitted only for exact composition/trend
decomposition and are explicitly labelled ``_pooled``.

Primary tests at fixed concentration
------------------------------------
* relay available (R_fwd_1 >= 1) versus dead end;
* ion present versus ion free around destination B;
* high versus low fixed ion-crowding fraction;
* two-step forward chain versus no two-step chain.

A statistically null mechanism test is a scientific result, not a pipeline
failure.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import definitions as D  # noqa: E402

STAGE = "stage4b_postprocess"
STAGE_VERSION = "1.0.0-candidate"
SOURCE_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
FATES = ("backhop", "single", "forward")
OUTCOMES = (
    "next_direction_cos", "P_next_forward", "P_next_backward",
    "is_backhop", "is_single", "is_forward",
)

GROUP_STATE = {
    "by_relay": "relay_state",
    "by_ion_presence": "ion_presence_state",
    "by_ion_fraction": "ion_fraction_state",
    "by_two_step": "two_step_state",
}


def read_stage4(indir: Path, systems: Sequence[str]) -> Dict[str, pd.DataFrame]:
    """Read only explicit physical-system directories."""
    out: Dict[str, pd.DataFrame] = {}
    for key in ("blocks", "diagnostics"):
        paths = [indir / system / f"stage4_{key}.csv"
                 for system in systems]
        missing = [str(path) for path in paths if not path.exists()]
        if missing:
            raise SystemExit(
                f"Missing Stage 4 {key} inputs:\n  " + "\n  ".join(missing)
            )
        parts = [pd.read_csv(path) for path in paths]
        out[key] = pd.concat(parts, ignore_index=True)

    blocks = out["blocks"]
    expected = {
        "overall", "by_fate", "by_relay", "by_relay_prevdir",
        "by_ion_presence", "by_ion_fraction", "by_two_step",
    }
    present = set(blocks["_grouped"].dropna().astype(str).unique())
    missing_groups = expected - present
    if missing_groups:
        raise SystemExit(
            "Stage 4 calculator/postprocessor schema mismatch.\n"
            f"Expected groupings: {sorted(expected)}\n"
            f"Present groupings : {sorted(present)}\n"
            f"Missing           : {sorted(missing_groups)}"
        )
    print("  systems found  :", [
        s for s in systems if s in set(blocks["system"])
    ])
    return out


def split(blocks: pd.DataFrame, grouping: str) -> pd.DataFrame:
    return blocks[blocks["_grouped"].astype(str) == grouping].copy()


def numeric_mean_columns(frame: pd.DataFrame,
                         keys: Iterable[str]) -> List[str]:
    skip = set(keys) | {
        "system", "c_M", "block", "_grouped", "n_rows_block"
    }
    return [
        column for column in frame.columns
        if column not in skip
        and not column.endswith("__n")
        and pd.api.types.is_numeric_dtype(frame[column])
    ]


def pooled_event_weighted(frame: pd.DataFrame,
                          group_keys: Sequence[str],
                          value_columns: Sequence[str]) -> pd.DataFrame:
    """Reconstruct exact event-weighted means from block means and counts."""
    rows: List[Dict[str, object]] = []
    for keys, group in frame.groupby(
            list(group_keys), dropna=False, sort=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        rec: Dict[str, object] = dict(zip(group_keys, keys))
        rec["n_rows_total_pooled"] = int(group["n_rows_block"].sum())
        for column in value_columns:
            count_col = f"{column}__n"
            if column not in group or count_col not in group:
                continue
            values = pd.to_numeric(group[column], errors="coerce").to_numpy(float)
            counts = pd.to_numeric(group[count_col], errors="coerce").to_numpy(float)
            valid = np.isfinite(values) & np.isfinite(counts) & (counts > 0)
            total = float(np.sum(counts[valid])) if valid.any() else 0.0
            rec[f"{column}_pooled"] = (
                float(np.sum(values[valid] * counts[valid]) / total)
                if total > 0 else np.nan
            )
            rec[f"{column}_n_events"] = int(round(total))
        rows.append(rec)
    return pd.DataFrame(rows)


def aggregate_group(blocks: pd.DataFrame, grouping: str,
                    state_keys: Sequence[str]) -> pd.DataFrame:
    frame = split(blocks, grouping)
    if frame.empty:
        return pd.DataFrame()
    keys = [key for key in state_keys if key in frame.columns]
    values = numeric_mean_columns(frame, keys)
    output = D.across_blocks(
        frame, ["system", "c_M"] + keys, values
    )
    pooled = pooled_event_weighted(
        frame, ["system", "c_M"] + keys, values
    )
    if not pooled.empty:
        output = output.merge(
            pooled, on=["system", "c_M"] + keys, how="left"
        )
    return D.order_by_system(output)


def state_block_table(blocks: pd.DataFrame, grouping: str,
                      state_col: str) -> pd.DataFrame:
    frame = split(blocks, grouping)
    if frame.empty or state_col not in frame:
        return pd.DataFrame()
    return frame.copy()


def paired_contrast(blocks: pd.DataFrame, grouping: str,
                    state_col: str, high_state: str,
                    low_state: str) -> pd.DataFrame:
    """Paired high-minus-low differences within physical blocks."""
    frame = state_block_table(blocks, grouping, state_col)
    if frame.empty:
        return pd.DataFrame()

    high = frame[frame[state_col].astype(str) == high_state].copy()
    low = frame[frame[state_col].astype(str) == low_state].copy()
    join = ["system", "c_M", "block"]
    merged = high.merge(
        low, on=join, how="inner", suffixes=("_high", "_low")
    )

    rows: List[Dict[str, object]] = []
    for (system, c_M), group in merged.groupby(
            ["system", "c_M"], sort=False):
        rec: Dict[str, object] = {
            "system": system,
            "c_M": float(c_M),
            "conditioned_on": state_col,
            "state_high": high_state,
            "state_low": low_state,
            "n_paired_blocks": int(group["block"].nunique()),
            "n_events_high": int(group["n_rows_block_high"].sum()),
            "n_events_low": int(group["n_rows_block_low"].sum()),
        }
        for quantity in OUTCOMES:
            hi = f"{quantity}_high"
            lo = f"{quantity}_low"
            if hi not in group or lo not in group:
                continue
            h = pd.to_numeric(group[hi], errors="coerce").to_numpy(float)
            l = pd.to_numeric(group[lo], errors="coerce").to_numpy(float)
            valid = np.isfinite(h) & np.isfinite(l)
            if not valid.any():
                continue
            delta = h[valid] - l[valid]
            rec[f"{quantity}_high_mean"] = float(np.mean(h[valid]))
            rec[f"{quantity}_low_mean"] = float(np.mean(l[valid]))
            rec[f"delta_{quantity}"] = float(np.mean(delta))
            rec[f"delta_{quantity}_sem"] = D.sem(delta)
            rec[f"delta_{quantity}_nblocks"] = int(len(delta))
            sem = rec[f"delta_{quantity}_sem"]
            rec[f"z_{quantity}"] = (
                rec[f"delta_{quantity}"] / sem
                if np.isfinite(sem) and sem > 0 else np.nan
            )
            rec[f"significant_{quantity}"] = bool(
                (sem == 0 and rec[f"delta_{quantity}"] != 0)
                or (np.isfinite(sem) and sem > 0
                    and abs(rec[f"delta_{quantity}"]) > 2 * sem)
            )
        rows.append(rec)
    return D.order_by_system(pd.DataFrame(rows))


def state_pooled_table(blocks: pd.DataFrame, grouping: str,
                       state_col: str) -> pd.DataFrame:
    frame = state_block_table(blocks, grouping, state_col)
    if frame.empty:
        return pd.DataFrame()
    values = [quantity for quantity in OUTCOMES if quantity in frame]
    pooled = pooled_event_weighted(
        frame, ["system", "c_M", state_col], values
    )
    return D.order_by_system(pooled)


def trend_decomposition(blocks: pd.DataFrame, grouping: str,
                        state_col: str, high_state: str,
                        low_state: str) -> pd.DataFrame:
    """Exact event-weighted composition decomposition across concentration."""
    pooled = state_pooled_table(blocks, grouping, state_col)
    if pooled.empty:
        return pd.DataFrame()

    rows: List[Dict[str, object]] = []
    for quantity in ("next_direction_cos", "is_forward"):
        qcol = f"{quantity}_pooled"
        ncol = f"{quantity}_n_events"
        if qcol not in pooled or ncol not in pooled:
            continue

        system_records: List[Dict[str, object]] = []
        for (system, c_M), group in pooled.groupby(
                ["system", "c_M"], sort=False):
            hi = group[group[state_col].astype(str) == high_state]
            lo = group[group[state_col].astype(str) == low_state]
            if hi.empty or lo.empty:
                continue
            h, l = hi.iloc[0], lo.iloc[0]
            nh, nl = float(h[ncol]), float(l[ncol])
            denom = nh + nl
            if denom <= 0:
                continue
            fh = nh / denom
            muh = float(h[qcol])
            mul = float(l[qcol])
            overall = fh * muh + (1.0 - fh) * mul
            system_records.append({
                "system": system,
                "c_M": float(c_M),
                "fraction_high": fh,
                "mean_high": muh,
                "mean_low": mul,
                "overall_reconstructed": overall,
            })

        if len(system_records) < 2:
            continue
        table = pd.DataFrame(system_records).sort_values("c_M")
        dilute = table.iloc[0]
        concentrated = table.iloc[-1]
        observed = float(
            concentrated["overall_reconstructed"]
            - dilute["overall_reconstructed"]
        )
        composition = float(
            (concentrated["fraction_high"] - dilute["fraction_high"])
            * (dilute["mean_high"] - dilute["mean_low"])
        )
        percent = (
            100.0 * composition / observed
            if np.isfinite(observed) and abs(observed) > 1e-15 else np.nan
        )
        rows.append({
            "quantity": quantity,
            "state_variable": state_col,
            "state_high": high_state,
            "state_low": low_state,
            "observed_change": observed,
            "compositional_change": composition,
            "percent_of_trend_explained": percent,
            "conditional_shift_high": float(
                concentrated["mean_high"] - dilute["mean_high"]
            ),
            "conditional_shift_low": float(
                concentrated["mean_low"] - dilute["mean_low"]
            ),
            "fraction_high_dilute": float(dilute["fraction_high"]),
            "fraction_high_concentrated": float(
                concentrated["fraction_high"]
            ),
            "mean_high_dilute": float(dilute["mean_high"]),
            "mean_low_dilute": float(dilute["mean_low"]),
            "mean_high_concentrated": float(concentrated["mean_high"]),
            "mean_low_concentrated": float(concentrated["mean_low"]),
        })
    return pd.DataFrame(rows)


def build_invariants(blocks: pd.DataFrame,
                     diagnostics: pd.DataFrame,
                     overall: pd.DataFrame,
                     contrasts: Mapping[str, pd.DataFrame],
                     systems: Sequence[str]) -> D.InvariantSet:
    inv = D.InvariantSet(STAGE)

    def systems_complete():
        found = set(overall["system"]) if not overall.empty else set()
        expected = set(systems)
        return found == expected, f"found={sorted(found)}"
    inv.add("concentration_series_complete",
            "all six systems are present", systems_complete, fatal=True)

    def diagnostic_rows():
        if diagnostics.empty:
            return False, "no diagnostics"
        counts = diagnostics.groupby("system").size()
        ok = set(counts.index) == set(systems) and bool((counts == 1).all())
        return ok, f"rows={len(diagnostics)}"
    inv.add("diagnostics_one_per_system",
            "exactly one diagnostics row per system",
            diagnostic_rows, fatal=True)

    def source_closure():
        if diagnostics.empty:
            return False, "no diagnostics"
        ok = bool((
            (diagnostics["stage3_events_all"]
             == diagnostics["stage4_events_processed"])
            & (diagnostics["stage3_events_complete"]
               == diagnostics["stage4_events_complete_aggregated"])
            & (diagnostics["stage3_fingerprint_sha256_complete"]
               == diagnostics["stage4_fingerprint_sha256_complete"])
        ).all())
        return ok, f"complete={int(diagnostics['stage3_events_complete'].sum()):,}"
    inv.add("stage3_event_source_closure",
            "exact Stage 3 event set and fingerprint",
            source_closure, fatal=True)

    def block_counts():
        if overall.empty:
            return False, "no overall table"
        bad = []
        for system in systems:
            drow = diagnostics[diagnostics["system"] == system]
            expected = (
                int(drow.iloc[0]["n_complete_blocks"])
                if not drow.empty else -1
            )
            row = overall[overall["system"] == system]
            if row.empty or int(row.iloc[0]["n_blocks"]) != expected:
                found = "missing" if row.empty else int(row.iloc[0]["n_blocks"])
                bad.append(f"{system}:{found}/{expected}")
        return not bad, "complete 1 ns blocks" if not bad else "; ".join(bad)
    inv.add("block_counts", "all physical blocks used once",
            block_counts, fatal=True)

    def probability_closure():
        if overall.empty:
            return False, "no overall table"
        required = [f"is_{f}_mean" for f in FATES]
        if not set(required).issubset(overall.columns):
            return False, f"missing {set(required) - set(overall.columns)}"
        total = sum(pd.to_numeric(overall[column]) for column in required)
        error = float(np.nanmax(np.abs(total - 1.0)))
        return error < 1e-12, f"max |sumP-1|={error:.3e}"
    inv.add("fate_probability_closure",
            "walker-resolved fate probabilities sum to one",
            probability_closure, fatal=True)

    def geometry_closure():
        if diagnostics.empty:
            return False, "no diagnostics"
        mismatch = int(diagnostics["stage3_geometry_mismatches"].sum())
        trajectory = int(diagnostics["catalogue_trajectory_mismatches"].sum())
        return mismatch == 0 and trajectory == 0, (
            f"geometry={mismatch}; catalogue/trajectory={trajectory}"
        )
    inv.add("stage3_geometry_closure",
            "relay run reproduces Stage 3 event geometry",
            geometry_closure, fatal=True)

    def paired_tests():
        detail = []
        for name, table in contrasts.items():
            n = len(table)
            detail.append(f"{name}:{n}/{len(systems)}")
        relay_ok = len(contrasts.get("relay", pd.DataFrame())) == len(systems)
        return relay_ok, "; ".join(detail)
    inv.add("paired_conditioning_formed",
            "relay test is paired in all systems; other states may be absent",
            paired_tests, fatal=True)

    def aliasing_reported():
        if overall.empty or "set_walker_disagree_mean" not in overall:
            return False, "aliasing column missing"
        maximum = float(overall["set_walker_disagree_mean"].max())
        return True, f"max set/walker disagreement={100*maximum:.3f}%"
    inv.add("walker_aliasing_reported",
            "walker-resolved fate is retained",
            aliasing_reported, fatal=False)

    return inv


def make_plots(outdir: Path, overall: pd.DataFrame,
               relay_contrast: pd.DataFrame,
               ion_contrast: pd.DataFrame,
               two_contrast: pd.DataFrame) -> None:
    import matplotlib.pyplot as plt

    outdir.mkdir(parents=True, exist_ok=True)

    if not overall.empty:
        fig, ax = plt.subplots(figsize=(6.4, 4.2))
        ax.errorbar(
            overall["c_M"], overall["relay_available_mean"],
            yerr=overall.get("relay_available_sem"), marker="o", capsize=3,
            label="forward relay available"
        )
        ax.errorbar(
            overall["c_M"], overall["has_two_step_local_mean"],
            yerr=overall.get("has_two_step_local_sem"), marker="s", capsize=3,
            label="two-step chain available"
        )
        ax.set_xlabel("KOH concentration (M)")
        ax.set_ylabel("Event fraction")
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(outdir / "stage4_relay_population.pdf")
        plt.close(fig)

    def contrast_plot(table: pd.DataFrame, name: str, title: str) -> None:
        if table.empty or "delta_is_forward" not in table:
            return
        fig, ax = plt.subplots(figsize=(6.4, 4.2))
        ax.errorbar(
            table["c_M"], table["delta_is_forward"],
            yerr=table.get("delta_is_forward_sem"), marker="o", capsize=3,
            label=r"$\Delta P_{\mathrm{forward}}$"
        )
        if "delta_next_direction_cos" in table:
            ax.errorbar(
                table["c_M"], table["delta_next_direction_cos"],
                yerr=table.get("delta_next_direction_cos_sem"),
                marker="s", capsize=3,
                label=r"$\Delta\langle\cos\theta_{\mathrm{next}}\rangle$"
            )
        ax.axhline(0.0, linewidth=1)
        ax.set_xlabel("KOH concentration (M)")
        ax.set_ylabel("High state - low state")
        ax.set_title(title)
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(outdir / name)
        plt.close(fig)

    contrast_plot(
        relay_contrast, "stage4_relay_contrast.pdf",
        "Forward relay available versus dead end"
    )
    contrast_plot(
        ion_contrast, "stage4_ion_presence_contrast.pdf",
        "Ion present versus ion free"
    )
    contrast_plot(
        two_contrast, "stage4_two_step_contrast.pdf",
        "Two-step chain versus no two-step chain"
    )


def write_tex(texdir: Path, overall: pd.DataFrame,
              relay: pd.DataFrame, decomposition: pd.DataFrame) -> None:
    texdir.mkdir(parents=True, exist_ok=True)
    if overall.empty:
        return
    low = overall.sort_values("c_M").iloc[0]
    high = overall.sort_values("c_M").iloc[-1]
    lines = [
        "% Auto-generated by stage4b_postprocess.py",
        rf"\newcommand{{\StageFourRelayDilute}}{{{low['relay_available_mean']:.3f}}}",
        rf"\newcommand{{\StageFourRelayConcentrated}}{{{high['relay_available_mean']:.3f}}}",
        rf"\newcommand{{\StageFourTwoStepDilute}}{{{low['has_two_step_local_mean']:.3f}}}",
        rf"\newcommand{{\StageFourTwoStepConcentrated}}{{{high['has_two_step_local_mean']:.3f}}}",
    ]
    if not relay.empty and "delta_is_forward" in relay:
        lines += [
            rf"\newcommand{{\StageFourRelayDeltaForwardMin}}{{{relay['delta_is_forward'].min():.3f}}}",
            rf"\newcommand{{\StageFourRelayDeltaForwardMax}}{{{relay['delta_is_forward'].max():.3f}}}",
        ]
    if not decomposition.empty:
        row = decomposition[decomposition["quantity"] == "is_forward"]
        if len(row):
            lines.append(
                rf"\newcommand{{\StageFourRelayTrendPercent}}{{{float(row.iloc[0]['percent_of_trend_explained']):.1f}}}"
            )
    (texdir / "gen_stage4_numbers.tex").write_text("\n".join(lines) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    ap.add_argument("--indir", required=True, type=Path)
    ap.add_argument("--outdir", type=Path, default=None)
    ap.add_argument("--figdir", type=Path, default=None)
    ap.add_argument("--texdir", type=Path, default=None)
    ap.add_argument("--make-plots", action="store_true")
    ap.add_argument("--write-tex", action="store_true")
    ap.add_argument("--systems", nargs="+", default=D.SYSTEM_ORDER)
    args = ap.parse_args()

    indir = args.indir.resolve()
    outdir = (args.outdir or indir / "postprocessed").resolve()
    figdir = (args.figdir or outdir / "figures").resolve()
    texdir = (args.texdir or outdir / "tex").resolve()
    outdir.mkdir(parents=True, exist_ok=True)

    tables = read_stage4(indir, args.systems)
    blocks = tables["blocks"]
    diagnostics = tables["diagnostics"]

    print("#" * 100)
    print(f"STAGE 4b — RELAY POSTPROCESSING v{STAGE_VERSION}")
    print(f"  definitions : v{D.__version__}")
    print(f"  input       : {indir}")
    print(f"  output      : {outdir}")
    print("  statistics  : paired complete-block contrasts")
    print("#" * 100)

    overall = aggregate_group(blocks, "overall", [])
    by_fate = aggregate_group(blocks, "by_fate", ["fate"])
    by_previous = aggregate_group(
        blocks, "by_relay_prevdir",
        ["relay_state", "previous_direction_label"]
    )

    relay_conditional = aggregate_group(
        blocks, "by_relay", ["relay_state"]
    )
    relay_contrast = paired_contrast(
        blocks, "by_relay", "relay_state",
        "relay_available", "dead_end"
    )
    relay_decomp = trend_decomposition(
        blocks, "by_relay", "relay_state",
        "relay_available", "dead_end"
    )

    ion_conditional = aggregate_group(
        blocks, "by_ion_presence", ["ion_presence_state"]
    )
    ion_contrast = paired_contrast(
        blocks, "by_ion_presence", "ion_presence_state",
        "ion_present", "ion_free"
    )
    ion_decomp = trend_decomposition(
        blocks, "by_ion_presence", "ion_presence_state",
        "ion_present", "ion_free"
    )

    ion_fraction_conditional = aggregate_group(
        blocks, "by_ion_fraction", ["ion_fraction_state"]
    )
    ion_states = sorted(
        ion_fraction_conditional["ion_fraction_state"].dropna().astype(str).unique()
    ) if not ion_fraction_conditional.empty else []
    if len(ion_states) == 2:
        ion_hi = next(state for state in ion_states if ">=" in state)
        ion_lo = next(state for state in ion_states if "<" in state)
        ion_fraction_contrast = paired_contrast(
            blocks, "by_ion_fraction", "ion_fraction_state", ion_hi, ion_lo
        )
        ion_fraction_decomp = trend_decomposition(
            blocks, "by_ion_fraction", "ion_fraction_state", ion_hi, ion_lo
        )
    else:
        ion_fraction_contrast = pd.DataFrame()
        ion_fraction_decomp = pd.DataFrame()

    two_conditional = aggregate_group(
        blocks, "by_two_step", ["two_step_state"]
    )
    two_contrast = paired_contrast(
        blocks, "by_two_step", "two_step_state",
        "two_step", "no_two_step"
    )
    two_decomp = trend_decomposition(
        blocks, "by_two_step", "two_step_state",
        "two_step", "no_two_step"
    )

    alias_cols = [
        column for column in [
            "system", "c_M", "n_blocks", "n_rows_total",
            "set_walker_disagree_mean", "set_walker_disagree_sem",
            "set_walker_disagree_nblocks",
        ] if column in overall
    ]
    aliasing = overall[alias_cols].copy()

    outputs = {
        "compact": overall,
        "by_fate": by_fate,
        "by_previous_memory": by_previous,
        "relay_conditional": relay_conditional,
        "relay_contrast": relay_contrast,
        "relay_trend_decomposition": relay_decomp,
        "ion_presence_conditional": ion_conditional,
        "ion_presence_contrast": ion_contrast,
        "ion_presence_trend_decomposition": ion_decomp,
        "ion_fraction_conditional": ion_fraction_conditional,
        "ion_fraction_contrast": ion_fraction_contrast,
        "ion_fraction_trend_decomposition": ion_fraction_decomp,
        "two_step_conditional": two_conditional,
        "two_step_contrast": two_contrast,
        "two_step_trend_decomposition": two_decomp,
        "aliasing": aliasing,
        "diagnostics": diagnostics,
    }

    for name, table in outputs.items():
        if table is not None and not table.empty:
            table.to_csv(outdir / f"stage4_{name}.csv", index=False)
            print(f"  wrote stage4_{name}.csv  rows={len(table):,}")

    contrasts = {
        "relay": relay_contrast,
        "ion_presence": ion_contrast,
        "ion_fraction": ion_fraction_contrast,
        "two_step": two_contrast,
    }
    invariants = build_invariants(
        blocks, diagnostics, overall, contrasts, args.systems
    )
    invariants.run(verbose=True)
    invariants.to_frame().to_csv(
        outdir / "stage4_postprocess_invariants.csv", index=False
    )

    provenance = {
        "stage": STAGE,
        "stage4b_source_version": STAGE_VERSION,
        "stage4b_source_sha256": SOURCE_SHA256,
        "definitions_version": D.__version__,
        "input": str(indir),
        "statistical_unit": "complete 1 ns block",
        "conditional_contrast": "paired high-minus-low within block",
        "pooled_estimator_scope": "composition/trend decomposition only",
        "files": sorted(
            path.name for path in outdir.glob("stage4_*.csv")
        ),
    }
    (outdir / "stage4_postprocess_provenance.json").write_text(
        json.dumps(provenance, indent=2, sort_keys=True) + "\n"
    )

    if args.make_plots:
        make_plots(
            figdir, overall, relay_contrast, ion_contrast, two_contrast
        )
        print(f"  figures -> {figdir}")
    if args.write_tex:
        write_tex(texdir, overall, relay_contrast, relay_decomp)
        print(f"  LaTeX -> {texdir}")

    print("\nRELAY DESCRIPTORS VS CONCENTRATION")
    preferred = [
        "system", "c_M", "n_blocks", "R_fwd_1_mean", "R_fwd_1_sem",
        "relay_available_mean", "dead_end_mean", "R_fwd_2_local_mean",
        "has_two_step_local_mean", "ion_crowding_B_mean",
        "nacc_A_pre_mean", "next_direction_cos_mean",
        "next_direction_cos_sem", "is_forward_mean",
    ]
    print(overall[[c for c in preferred if c in overall]].to_string(
        index=False, float_format=lambda x: f"{x:.6g}"
    ))

    def print_contrast(title: str, table: pd.DataFrame) -> None:
        print("\n" + title)
        if table.empty:
            print("<no paired states>")
            return
        cols = [
            c for c in [
                "system", "c_M", "n_paired_blocks",
                "n_events_high", "n_events_low",
                "delta_next_direction_cos", "delta_next_direction_cos_sem",
                "significant_next_direction_cos",
                "delta_is_forward", "delta_is_forward_sem",
                "significant_is_forward",
            ] if c in table
        ]
        print(table[cols].to_string(
            index=False, float_format=lambda x: f"{x:.6g}"
        ))

    print_contrast("PAIRED RELAY TEST", relay_contrast)
    print_contrast("PAIRED ION-PRESENCE TEST", ion_contrast)
    print_contrast("PAIRED FIXED ION-FRACTION TEST", ion_fraction_contrast)
    print_contrast("PAIRED TWO-STEP TEST", two_contrast)

    print(f"\nSTAGE 4b complete -> {outdir}")


if __name__ == "__main__":
    main()
