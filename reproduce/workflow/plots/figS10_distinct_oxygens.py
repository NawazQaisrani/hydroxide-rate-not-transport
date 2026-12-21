#!/usr/bin/env python3
"""Fig. S10: distinct oxygens visited per window of 100 transfers versus nominal loading w.

Reads data/source_data/figS10_distinct_oxygens.csv and, for the KOH loading
w = waters / KOH units, data/source_data/tableS1a_KOH_conditions.csv.
Writes <out>/FigS10_distinct_oxygens.pdf.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

TEAL = "#1b7c8c"


def read(path: Path):
    with path.open() as fh:
        return list(csv.DictReader(fh))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, default=Path(__file__).resolve().parents[2] / "data")
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[2] / "figures" / "output")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    src = a.data / "source_data"

    loading = {r["c_M"]: float(r["waters"]) / float(r["KOH_units"]) for r in read(src / "tableS1a_KOH_conditions.csv")}
    rows = read(src / "figS10_distinct_oxygens.csv")
    series = {"KOH": [], "AEM": []}
    for r in rows:
        w = loading[r["c_M"]] if r["system"] == "KOH" else float(r["lambda"])
        series[r["system"]].append((w, float(r["distinct_per_window"]), float(r["distinct_per_window_se"])))

    plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans", "axes.linewidth": 0.6,
                         "xtick.major.width": 0.6, "ytick.major.width": 0.6, "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 2, figsize=(5.2, 2.3), sharey=True)
    for ax, key, title, lab in zip(axes, ("KOH", "AEM"), ("Aqueous KOH, 333 K", "AEM, 350 K"), "ab"):
        x, y, e = zip(*sorted(series[key]))
        ax.errorbar(x, y, yerr=e, color=TEAL, marker="o", mfc="white", ms=4, lw=1, capsize=2)
        ax.set_xscale("log")
        ax.set_xlim(120, 1.6)
        ax.set_xticks([100, 50, 20, 10, 5, 2])
        ax.set_xticklabels(["100", "50", "20", "10", "5", "2"])
        ax.minorticks_off()
        ax.set_ylim(0, 15)
        ax.set_title(title, fontsize=8)
        ax.set_xlabel("Nominal loading, $w$")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.text(-0.24, 1.06, lab, transform=ax.transAxes, fontweight="bold", fontsize=9)
    axes[0].set_ylabel("Distinct oxygens\nper 100 transfers")
    fig.tight_layout()
    fig.savefig(a.out / "FigS10_distinct_oxygens.pdf")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
