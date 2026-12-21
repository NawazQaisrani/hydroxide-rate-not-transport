#!/usr/bin/env python3
"""Distinct oxygens visited per window of transfers (SI Note 3, Fig. S10; main-text Results).

For every hydroxide path, the transfer sequence inside one complete 1 ns block is cut
into consecutive windows of K transfers. In each window we count the distinct oxygens
that carry the hydroxide, including the starting oxygen of the window. All recorded
transfers are kept (no dwell filter). Values are averaged over windows inside each
block, then over blocks (mean and block standard error).

Inputs (transfer-event files, one folder per condition, written by the event extraction
of the analysis pipeline; not stored in this repository, see data/raw/README.md):
  KOH : <koh-events>/<system>/events.npz and diagnostics.json  (diagnostics give c_M)
  AEM : <aem-events>/AEM_T350K_lambda<l>/events.npz
Each events.npz holds per-transfer arrays: frame, block, walker, old_o, new_o.
In the AEM, a walker is one continuously aqueous path (a captured and released
hydroxide starts a new walker), so windows never cross a capture.

Outputs (data/source_data/):
  figS10_distinct_oxygens.csv   K = 100: mean and block SE of distinct oxygens per window
                                and of the fraction of transfers that reach a new oxygen
  figS10_window_check.csv       new-oxygen fraction for K = 20, 50, 100, 200

Usage:
  python analysis/distinct_oxygens.py --koh-events <dir> --aem-events <dir> [--out data/source_data]
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

KOH_SYSTEMS = ["1koh", "2koh", "4koh", "10koh", "18koh", "25koh"]
AEM_LAMBDAS = [50, 20, 15, 12, 10, 5]
WINDOWS = [20, 50, 100, 200]
K_MAIN = 100


def sequences(npz):
    """Yield (block, old_o, new_o) for each hydroxide path inside each complete block, in time order."""
    blk = npz["block"].astype(np.int64)
    wk = npz["walker"].astype(np.int64)
    fr = npz["frame"].astype(np.int64)
    order = np.lexsort((fr, wk, blk))
    blk, wk = blk[order], wk[order]
    old, new = npz["old_o"][order].astype(np.int64), npz["new_o"][order].astype(np.int64)
    key = blk * 10**6 + wk
    cut = np.flatnonzero(np.diff(key)) + 1
    for s, e in zip(np.r_[0, cut], np.r_[cut, len(key)]):
        if blk[s] >= 0:
            yield int(blk[s]), old[s:e], new[s:e]


def window_stats(path: Path, K: int):
    """Block means of distinct oxygens per K-transfer window; returns per-block arrays."""
    z = np.load(path)
    per_block: dict[int, list[int]] = {}
    broken = 0
    for b, old, new in sequences(z):
        if len(new) > 1 and not np.all(old[1:] == new[:-1]):
            broken += 1                      # carrier chain must be continuous inside a path
        for w0 in range(0, len(new) - K + 1, K):
            visited = {int(old[w0])} | set(new[w0:w0 + K].tolist())
            per_block.setdefault(b, []).append(len(visited))
    if broken:
        raise RuntimeError(f"{path}: {broken} paths with a broken carrier chain")
    return np.array([np.mean(v) for _, v in sorted(per_block.items())])


def mean_se(x):
    return float(x.mean()), float(x.std(ddof=1) / np.sqrt(len(x)))


def conditions(koh_dir: Path, aem_dir: Path):
    for s in KOH_SYSTEMS:
        d = koh_dir / s
        c = json.loads((d / "diagnostics.json").read_text())["c_M"]
        yield "KOH", c, "", d / "events.npz"
    for lam in AEM_LAMBDAS:
        yield "AEM", "", lam, aem_dir / f"AEM_T350K_lambda{lam}" / "events.npz"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--koh-events", type=Path, required=True)
    ap.add_argument("--aem-events", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "data" / "source_data")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    main_rows, check_rows = [], []
    for system, c, lam, path in conditions(a.koh_events, a.aem_events):
        fr = {}
        for K in WINDOWS:
            blocks = window_stats(path, K)
            m, se = mean_se(blocks)
            fm, fse = mean_se((blocks - 1) / K)
            fr[K] = fm
            if K == K_MAIN:
                main_rows.append([system, c, lam, K, len(blocks), f"{m:.3f}", f"{se:.3f}", f"{fm:.4f}", f"{fse:.4f}"])
        check_rows.append([system, c, lam] + [f"{fr[K]:.4f}" for K in WINDOWS])
        print(f"{system} {c or lam}: distinct/{K_MAIN} = {main_rows[-1][5]} +- {main_rows[-1][6]}")

    with (a.out / "figS10_distinct_oxygens.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["system", "c_M", "lambda", "K", "n_blk", "distinct_per_window", "distinct_per_window_se",
                    "new_oxygen_fraction", "new_oxygen_fraction_se"])
        w.writerows(main_rows)
    with (a.out / "figS10_window_check.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["system", "c_M", "lambda"] + [f"new_oxygen_fraction_K{K}" for K in WINDOWS])
        w.writerows(check_rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
