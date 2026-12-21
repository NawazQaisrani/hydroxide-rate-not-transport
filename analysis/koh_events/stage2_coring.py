#!/usr/bin/env python3
"""
stage2_coring.py — STAGE 2: is the rate/correlation split a convention?

Gamma_raw and f_eff are each defined relative to what counts as an event; only
their product D_str is not. This stage measures that directly by repeating the
whole factorisation under same-walker coring for a series of tau_core, using the
SAME estimator and fit window as Stage 1.

CORING RULE
    A raw walker event A -> B is accepted only if the SAME walker remains on B
    for at least tau_core. Global hydroxide occupancy is deliberately not used:
    in a multi-defect box a foreign hydroxide arriving at B would validate the
    interval falsely.

    Rejected flickers are COMPRESSED OUT, not deleted. The cored walker stays on
    its previous accepted site until a stable candidate appears, so the accepted
    jump runs previous_site -> stable_new_site and no displacement is discarded.

WHY tau_core = 0 IS MANDATORY
    With zero coring the analysis must reduce exactly to Stage 1. It is the
    validation point, and the invariant is FATAL.

TRAJECTORY PASSES
    1. identity and raw walker events
    2. jump vectors at the union of all event frames, for every tau at once
    Everything after that is in memory.

USAGE
    python stage2_coring.py --root . --systems 25koh --outdir results/tables/stage2_coring
"""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import definitions as D                                     # noqa: E402

STAGE = "stage2_coring"


# =============================================================================
# pass 1 — identity and raw walker events
# =============================================================================

def collect_raw_events(system: str, xyz: Path, box: float, n_oh: int,
                       n_atoms: int, prm: D.Params, bframes: int,
                       max_frames: Optional[int], progress: int):
    events: List[Dict[str, int]] = []
    prev_O = prev_mask = None
    walker_site: Dict[int, int] = {}
    site_walker: Dict[int, int] = {}
    initial_site: Dict[int, int] = {}
    n_frames = fallback = mismatch = unknown = 0
    O_idx = H_idx = None

    for frame, symbols, coords in D.iter_xyz(xyz, n_atoms, True, max_frames):
        if O_idx is None:
            O_idx, H_idx, _ = D.species_indices(symbols)
        Opos, Hpos = coords[O_idx], coords[H_idx]
        mask, _h2o, _cnt, fb = D.assign_hydroxide(Opos, Hpos, box, n_oh,
                                                  prm.oh_switch_r0, prm.oh_switch_a)
        if fb:
            fallback += 1

        if not walker_site:
            sites = np.sort(np.where(mask)[0])
            walker_site = {int(w): int(s) for w, s in enumerate(sites)}
            site_walker = {int(s): int(w) for w, s in walker_site.items()}
            initial_site = dict(walker_site)

        if prev_mask is not None and not np.array_equal(prev_mask, mask):
            removed = np.where(prev_mask & (~mask))[0]
            added = np.where(mask & (~prev_mask))[0]
            pairs, mism = D.pair_events(removed, added, prev_O, Opos, box)
            if mism:
                mismatch += 1
            for A, B, _d in pairs:
                w = site_walker.get(int(A))
                if w is None:                       # bookkeeping failure, count it
                    unknown += 1
                    continue
                events.append({"frame": int(frame), "block": int(frame // bframes),
                               "walker": int(w), "old": int(A), "new": int(B)})
                site_walker.pop(int(walker_site[w]), None)
                walker_site[w] = int(B)
                site_walker[int(B)] = int(w)

        prev_O, prev_mask = Opos.copy(), mask.copy()
        n_frames = frame + 1
        if progress and n_frames % progress == 0:
            print(f"    {system}: {n_frames:,} frames, {len(events):,} raw events",
                  flush=True)

    return (pd.DataFrame(events), initial_site, n_frames,
            {"fallback": fallback, "mismatch": mismatch, "unknown_walker": unknown})


# =============================================================================
# coring
# =============================================================================

def build_cored(raw: pd.DataFrame, initial_site: Dict[int, int], tau_fs: float,
                prm: D.Params, bframes: int, n_frames: int) -> pd.DataFrame:
    """Compress flickers shorter than tau_core out of each walker's site sequence."""
    core_frames = int(round(tau_fs / prm.saved_dt_fs))
    if raw.empty:
        return pd.DataFrame()
    rows = []
    for w, g0 in raw.sort_values(["walker", "frame"]).groupby("walker", sort=False):
        g = g0.reset_index(drop=True)
        frames = g["frame"].to_numpy()
        news = g["new"].to_numpy()
        site = int(initial_site[int(w)])
        for i in range(len(g)):
            cand = int(news[i])
            if cand == site:                       # already there: nothing to accept
                continue
            f = int(frames[i])
            nxt = int(frames[i + 1]) if i + 1 < len(g) else None
            end = f + core_frames
            if end >= n_frames:                    # cannot verify stability
                continue
            if nxt is not None and nxt <= end:     # walker left too soon
                continue
            rows.append({"frame": f, "block": int(f // bframes), "walker": int(w),
                         "old": site, "new": cand,
                         "residence_fs": ((nxt - f) * prm.saved_dt_fs
                                          if nxt is not None else np.inf)})
            site = cand
    return pd.DataFrame(rows)


def fill_jump_vectors(cored_by_tau: Dict[float, pd.DataFrame], xyz: Path,
                      box: float, n_atoms: int, max_frames: Optional[int]) -> None:
    """
    One trajectory pass filling the structural jump vector for EVERY tau.

    The vectors depend only on (frame, old, new), so the union of triples across
    all tau is resolved in a single read rather than one read per tau.
    """
    need = defaultdict(list)
    for tau, df in cored_by_tau.items():
        for c in ["dstr_x", "dstr_y", "dstr_z", "dstr2"]:
            df[c] = np.nan
        if df.empty:
            continue
        for idx, f, o, n in zip(df.index.to_numpy(), df["frame"].to_numpy(),
                                df["old"].to_numpy(), df["new"].to_numpy()):
            need[int(f)].append((tau, int(idx), int(o), int(n)))
    if not need:
        return
    O_idx = None
    for frame, symbols, coords in D.iter_xyz(xyz, n_atoms, False, max_frames):
        if O_idx is None:
            O_idx, _H, _K = D.species_indices(symbols)
        hits = need.get(int(frame))
        if not hits:
            continue
        Opos = coords[O_idx]
        for tau, idx, o, n in hits:
            v = D.mic(Opos[n] - Opos[o], box)      # D5: both oxygens at t+dt
            df = cored_by_tau[tau]
            df.at[idx, "dstr_x"], df.at[idx, "dstr_y"], df.at[idx, "dstr_z"] = v
            df.at[idx, "dstr2"] = float(np.dot(v, v))


# =============================================================================
# per-block transport of a cored sequence
# =============================================================================

def cored_block_transport(g: pd.DataFrame, n_oh: int, bframes: int, dt_ps: float,
                          prm: D.Params, windows: List[Tuple[float, float]]):
    """
    Lag-resolved MSD of the cored structural walk, identical in construction to
    Stage 1: increments placed on the frame grid, then time-origin averaging.
    """
    inc = np.zeros((bframes, n_oh, 3))
    if not g.empty:
        loc = (g["frame"].to_numpy() % bframes).astype(int)
        w = g["walker"].to_numpy().astype(int)
        v = g[["dstr_x", "dstr_y", "dstr_z"]].to_numpy(dtype=float)
        ok = np.isfinite(v).all(axis=1) & (w >= 0) & (w < n_oh)
        np.add.at(inc, (loc[ok], w[ok]), v[ok])
    pos = np.cumsum(inc, axis=0)
    msd = D.msd_from_positions(pos, dt_ps, prm.lags_ps)
    out = {}
    for (fmin, fmax) in windows:
        Dstr, slope, r2, npts = D.fit_diffusion(msd, "msd_A2", fmin, fmax)
        out[(fmin, fmax)] = (Dstr, r2, npts)
    return out, msd


def jump_stats(g: pd.DataFrame, n_oh: int, kmax: int):
    """<|dr|^2> and C_k within one block; sequences never cross a boundary."""
    if g.empty:
        return np.nan, {}
    acc = {k: [] for k in range(kmax + 1)}
    for _w, gw in g.sort_values(["walker", "frame"]).groupby("walker", sort=False):
        v = gw[["dstr_x", "dstr_y", "dstr_z"]].to_numpy(dtype=float)
        v = v[np.isfinite(v).all(axis=1)]
        if len(v) < 1:
            continue
        acc[0].append(np.sum(v * v, axis=1))
        for k in range(1, kmax + 1):
            if len(v) > k:
                acc[k].append(np.sum(v[:-k] * v[k:], axis=1))
    if not acc[0]:
        return np.nan, {}
    C0 = float(np.concatenate(acc[0]).mean())
    ck = {}
    for k in range(kmax + 1):
        if acc[k]:
            a = np.concatenate(acc[k])
            ck[k] = {"Ck": float(a.mean()),
                     "Ck_over_C0": float(a.mean() / C0) if C0 else np.nan,
                     "n_pairs": int(a.size)}
    return C0, ck


# =============================================================================
# per-system driver
# =============================================================================

def analyse_system(system: str, root: Path, traj_name: str, prm: D.Params,
                   windows: List[Tuple[float, float]], max_frames: Optional[int],
                   progress: int) -> Dict[str, pd.DataFrame]:
    meta = D.system_meta(system)
    box, n_oh = float(meta["box"]), int(meta["n_OH"])
    c_M, n_atoms = float(meta["c_M"]), int(meta["n_atoms"])
    xyz = root / system / traj_name
    if not xyz.exists():
        raise FileNotFoundError(xyz)

    dt_ps = prm.saved_dt_fs / 1000.0
    bframes = D.block_frames(prm.block_ps, prm.saved_dt_fs)

    print("\n" + "=" * 96)
    print(f"STAGE 2 | {system}: c={c_M} M, N_OH={n_oh}")
    print(f"  tau_core / fs : {list(prm.tau_core_fs)}")
    print(f"  fit windows   : {['%g:%g' % w for w in windows]}")
    print("=" * 96, flush=True)

    print("  pass 1/2: identity and raw events", flush=True)
    raw, init_site, n_frames, diag = collect_raw_events(
        system, xyz, box, n_oh, n_atoms, prm, bframes, max_frames, progress)
    n_blocks = D.n_complete_blocks(n_frames, prm.block_ps, prm.saved_dt_fs)
    raw = raw[raw["block"] < n_blocks]                    # D7: drop partial block
    print(f"  {system}: {n_frames:,} frames, {n_blocks} complete blocks, "
          f"{len(raw):,} raw events", flush=True)

    cored = {float(t): build_cored(raw, init_site, float(t), prm, bframes, n_frames)
             for t in prm.tau_core_fs}
    for t in prm.tau_core_fs:
        cored[float(t)] = cored[float(t)][cored[float(t)]["block"] < n_blocks] \
            if not cored[float(t)].empty else cored[float(t)]
        print(f"    tau={t:>5g} fs : {len(cored[float(t)]):,} cored events", flush=True)

    print("  pass 2/2: jump vectors for every tau in one read", flush=True)
    fill_jump_vectors(cored, xyz, box, n_atoms, max_frames)

    block_rows, ck_rows = [], []
    for t in prm.tau_core_fs:
        tau = float(t)
        df = cored[tau]
        for b in range(n_blocks):
            g = df[df["block"] == b] if not df.empty else pd.DataFrame()
            n_ev = int(len(g))
            gamma = n_ev / (n_oh * prm.block_ps)
            jsq, ck = jump_stats(g, n_oh, prm.kmax)
            fits, _msd = cored_block_transport(g, n_oh, bframes, dt_ps, prm, windows)
            for k, rec in ck.items():
                ck_rows.append({"system": system, "c_M": c_M, "tau_core_fs": tau,
                                "block": b, "k": k, **rec})
            for (fmin, fmax), (Dstr, r2, npts) in fits.items():
                D0 = gamma * jsq / 6.0 if np.isfinite(jsq) else np.nan
                block_rows.append({
                    "system": system, "c_M": c_M, "n_OH": n_oh, "block": b,
                    "tau_core_fs": tau, "fit_window": f"{fmin:g}:{fmax:g}",
                    "n_events": n_ev, "Gamma_core_per_OH_ps": gamma,
                    "jump_msq_A2": jsq, "D0_A2_per_ps": D0,
                    "D_str_A2_per_ps": Dstr, "fit_R2": r2, "n_fit_points": npts,
                    "f_eff": Dstr / D0 if np.isfinite(D0) and D0 else np.nan,
                    "mean_residence_fs": (float(g["residence_fs"]
                                                .replace(np.inf, np.nan).mean())
                                          if n_ev else np.nan)})
        sel = [r for r in block_rows if r["tau_core_fs"] == tau
               and r["fit_window"] == f"{windows[0][0]:g}:{windows[0][1]:g}"]
        if sel:
            gm = np.nanmean([r["Gamma_core_per_OH_ps"] for r in sel])
            ds = np.nanmean([r["D_str_A2_per_ps"] for r in sel])
            fe = np.nanmean([r["f_eff"] for r in sel])
            print(f"    tau={tau:>5g} fs : Gamma={gm:.5f} D_str={ds:.5f} "
                  f"f_eff={fe:.5f}", flush=True)

    diagnostics = pd.DataFrame([{
        "system": system, "c_M": c_M, "n_OH": n_oh, "n_frames": n_frames,
        "n_complete_blocks": n_blocks, "n_raw_events": int(len(raw)),
        "n_fallback_frames": diag["fallback"],
        "fallback_fraction": diag["fallback"] / max(n_frames, 1),
        "n_mismatch_frames": diag["mismatch"],
        "n_unknown_walker_events": diag["unknown_walker"]}])

    return {"blocks": pd.DataFrame(block_rows), "jumpcorr": pd.DataFrame(ck_rows),
            "diagnostics": diagnostics}


# =============================================================================
# invariants
# =============================================================================

def build_invariants(blocks: pd.DataFrame, diagnostics: pd.DataFrame,
                     prm: D.Params, primary: str,
                     check_reference: bool) -> D.InvariantSet:
    inv = D.InvariantSet(STAGE)
    g = blocks[blocks["fit_window"] == primary] if len(blocks) else blocks
    z = g[np.isclose(g["tau_core_fs"], 0.0)] if len(g) else g

    def tau0_present():
        return (not z.empty), ("tau_core = 0 present" if not z.empty else
                               "tau_core = 0 MISSING; the validation point is gone")
    inv.add("tau0_present", "zero coring must always be run", tau0_present, fatal=True)

    def tau0_matches():
        if not check_reference:
            return True, "skipped (reference checks disabled)"
        if z.empty:
            return False, "no tau_core = 0 data"
        agg = z.groupby("c_M").agg(Gamma=("Gamma_core_per_OH_ps", "mean"),
                                   jsq=("jump_msq_A2", "mean"),
                                   D_str=("D_str_A2_per_ps", "mean"),
                                   f_eff=("f_eff", "mean"))
        bad = []
        for c, r in agg.iterrows():
            for q, col in [("Gamma_raw", "Gamma"), ("jsq", "jsq"),
                           ("D_str", "D_str"), ("f_eff", "f_eff")]:
                ref = D.REFERENCE[q].get(round(float(c), 2))
                if ref is None:
                    continue
                ok, msg = D.close_to(float(r[col]), ref, tol_percent=1.0)
                if not ok:
                    bad.append(f"{c:g}M {q} {msg}")
        return (not bad), ("tau_core = 0 reproduces Stage 1 for every system"
                           if not bad else "; ".join(bad))
    inv.add("tau0_reproduces_stage1",
            "zero coring must reduce exactly to the raw analysis",
            tau0_matches, fatal=check_reference)

    def dstr_stable():
        if g.empty:
            return False, "no data"
        rows = []
        for tau, gg in g.groupby("tau_core_fs"):
            a = gg.groupby("c_M")["D_str_A2_per_ps"].mean().sort_index()
            if len(a) >= 2 and a.iloc[-1] != 0:
                rows.append((tau, a.iloc[0] / a.iloc[-1]))
        if not rows:
            return True, "needs >= 2 concentrations"
        vals = [r for _t, r in rows]
        txt = ", ".join(f"{t:g}fs:{r:.1f}" for t, r in rows)
        return (max(vals) / min(vals) < 2.0), f"D_str dilute/concentrated ratio  {txt}"
    inv.add("Dstr_ratio_invariant",
            "the transport collapse survives every event definition", dstr_stable)

    def sampling():
        if g.empty:
            return True, "no data"
        span = prm.fit_max_ps - prm.fit_min_ps
        worst = []
        for (tau, c), gg in g.groupby(["tau_core_fs", "c_M"]):
            rate = float(gg["Gamma_core_per_OH_ps"].mean())
            per_window = rate * prm.fit_max_ps
            if per_window < 10:
                worst.append(f"tau={tau:g}fs {c:g}M: {per_window:.1f} jumps "
                             f"per {prm.fit_max_ps:g} ps")
        return (not worst), ("all tau adequately sampled" if not worst
                             else "UNDERSAMPLED -> " + "; ".join(worst[:4]))
    inv.add("adequate_sampling",
            "fewer than 10 jumps in the fit window biases D_str low", sampling)

    def fb():
        if diagnostics.empty:
            return False, "no diagnostics"
        f = float(diagnostics["fallback_fraction"].max())
        return f < 1e-3, f"max identity-fallback fraction {f:.2e}"
    inv.add("identity_fallback_rare", "identity is effectively parameter-free", fb)
    return inv


# =============================================================================
# main
# =============================================================================

def main() -> None:
    ap = argparse.ArgumentParser(
        description="Stage 2: same-walker coring of the jump sequence.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--root", default=".")
    ap.add_argument("--systems", nargs="+", default=D.SYSTEM_ORDER)
    ap.add_argument("--trajectory-name", default="md_trajectory.xyz")
    ap.add_argument("--outdir", default="results/tables/stage2_coring")
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--progress", type=int, default=200000)
    ap.add_argument("--no-reference-checks", action="store_true")
    D.Params.add_arguments(ap)
    args = ap.parse_args()

    prm = D.Params.from_args(args)
    if not any(abs(t) < 1e-9 for t in prm.tau_core_fs):
        raise SystemExit("ERROR: tau_core = 0 must be included. It is the point "
                         "that validates Stage 2 against Stage 1.")
    windows = [(prm.fit_min_ps, prm.fit_max_ps)]
    primary = f"{windows[0][0]:g}:{windows[0][1]:g}"

    root = Path(args.root).resolve()
    base = Path(args.outdir)
    variant_dir = D.stage_outdir(base, prm)
    variant_dir.mkdir(parents=True, exist_ok=True)

    print("#" * 96)
    print(f"STAGE 2 — CORING   (definitions v{D.__version__})")
    print(f"  variant : {prm.variant_tag()}")
    print(f"  output  : {variant_dir}/<system>/")
    print(f"  systems : {args.systems}")
    print("#" * 96, flush=True)

    parts = defaultdict(list)
    for sysname in args.systems:
        sys_dir = D.stage_outdir(base, prm, sysname)
        sys_dir.mkdir(parents=True, exist_ok=True)
        res = analyse_system(sysname, root, args.trajectory_name, prm, windows,
                             args.max_frames, args.progress)
        for k, v in res.items():
            if v is not None and not v.empty:
                v.to_csv(sys_dir / f"stage2_{k}.csv", index=False)
                print(f"  wrote {sys_dir / f'stage2_{k}.csv'}  rows={len(v):,}")
                parts[k].append(v)
        D.write_provenance(sys_dir, STAGE, prm, {"system": sysname})

    merged = {k: D.order_by_system(pd.concat(v, ignore_index=True))
              for k, v in parts.items() if v}
    D.write_provenance(variant_dir, STAGE, prm,
                       {"systems": args.systems,
                        "note": "per-system tables live in <variant>/<system>/"})

    check_ref = not (args.no_reference_checks or args.max_frames is not None)
    if not check_ref:
        print("\n  NOTE: reference checks disabled. Not for the manuscript.")
    inv = build_invariants(merged.get("blocks", pd.DataFrame()),
                           merged.get("diagnostics", pd.DataFrame()),
                           prm, primary, check_ref)
    inv.run(verbose=True)
    tag = "_".join(args.systems) if len(args.systems) <= 2 else f"{len(args.systems)}systems"
    inv.to_frame().to_csv(variant_dir / f"stage2_invariants_{tag}.csv", index=False)
    print(f"\nSTAGE 2 complete -> {variant_dir}/<system>/")


if __name__ == "__main__":
    main()
