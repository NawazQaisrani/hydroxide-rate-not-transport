#!/usr/bin/env python3
"""
stage1_transport.py — STAGE 1: identity-tracked defect transport.

Computes, per system and per 1 ns block:

    D_tot = D_veh + D_str + D_cross      structural/vehicular decomposition
    Gamma_raw, <|dr|^2>, D_0, f_eff      the correlation-factor budget
    C_k / C_0, k = 1..kmax               jump autocorrelation
    diffusive exponent                   log-log MSD slope, sub-diffusion check

All definitions come from definitions.py. Nothing here redefines identity,
pairing, jump vectors, blocks or fitting.

INVARIANTS (checked on every run, printed, fatal ones abort)
    closure          D_tot - (D_veh + D_str + D_cross) ~ 0            FATAL
    budget           D_str ratio = D_0 ratio x f_eff ratio
    identity         |D(t)| == N_OH every frame (fallback fraction reported)
    reference        Gamma, jsq, D_str, f_eff vs the validated run     FATAL
    exponent         reports sub-diffusion; warns below 0.8

USAGE
    python stage1_transport.py --root . --systems 25koh --outdir results/stage1
    python stage1_transport.py --help          # all tunable parameters
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import definitions as D                                     # noqa: E402

STAGE = "stage1_transport"


# =============================================================================
# per-system analysis
# =============================================================================

def analyse_system(system: str, root: Path, traj_name: str, prm: D.Params,
                   fit_windows: List[tuple], outdir: Path,
                   max_frames: Optional[int], progress: int,
                   write_events: bool) -> Dict[str, pd.DataFrame]:
    meta = D.system_meta(system)
    box, n_oh = float(meta["box"]), int(meta["n_OH"])
    c_M, n_atoms = float(meta["c_M"]), int(meta["n_atoms"])
    xyz = root / system / traj_name
    if not xyz.exists():
        raise FileNotFoundError(xyz)

    dt_ps = prm.saved_dt_fs / 1000.0
    bframes = D.block_frames(prm.block_ps, prm.saved_dt_fs)

    print("\n" + "=" * 96)
    print(f"STAGE 1 | {system}: c={c_M} M, N_OH={n_oh}, box={box:.4f} A")
    print(f"  trajectory : {xyz}")
    print(f"  block      : {prm.block_ps:g} ps = {bframes} frames (partial discarded)")
    print(f"  fit windows: {['%g:%g' % w for w in fit_windows]}")
    print(f"  kmax       : {prm.kmax}")
    print("=" * 96, flush=True)

    O_idx = H_idx = None
    prev_O = prev_mask = None
    n_O = None

    cur_block = None
    local = 0
    b_tot = b_veh = b_str = None
    b_jumps: List[List[np.ndarray]] = []
    b_transfers = b_fallback = 0

    walker_o = walker_tot = walker_veh = walker_str = None

    msd_rows, diff_rows, ck_rows, ev_rows = [], [], [], []
    n_frames = fallback_total = transfers_total = mismatch_total = 0

    def finish_block(bid: int, n_rec: int, n_tr: int, n_fb: int) -> None:
        if b_tot is None or n_rec < bframes:          # partial block discarded, D7
            return
        pos_tot = b_tot[:n_rec]
        pos_veh = b_veh[:n_rec]
        pos_str = b_str[:n_rec]

        # MSDs and the cross correlation, on the shared lag grid
        rows = []
        for lag_ps in prm.lags_ps:
            lag = int(round(float(lag_ps) / dt_ps))
            if lag < 1 or lag >= n_rec:
                continue
            dt_ = pos_tot[lag:] - pos_tot[:-lag]
            dv_ = pos_veh[lag:] - pos_veh[:-lag]
            ds_ = pos_str[lag:] - pos_str[:-lag]
            mt = float(np.mean(np.sum(dt_ * dt_, axis=2)))
            mv = float(np.mean(np.sum(dv_ * dv_, axis=2)))
            ms = float(np.mean(np.sum(ds_ * ds_, axis=2)))
            cx = float(np.mean(2.0 * np.sum(dv_ * ds_, axis=2)))
            rows.append({"lag_ps": float(lag_ps), "lag_frames": lag,
                         "msd_tot_A2": mt, "msd_veh_A2": mv, "msd_str_A2": ms,
                         "cross_A2": cx, "closure_A2": mt - (mv + ms + cx),
                         "n_origins": int((n_rec - lag) * n_oh)})
        msd = pd.DataFrame(rows)
        for _, r in msd.iterrows():
            msd_rows.append({"system": system, "c_M": c_M, "block": bid, **r.to_dict()})

        # jump statistics for this block
        jsq, ck = jump_stats(b_jumps, prm.kmax)
        for k, rec in ck.items():
            ck_rows.append({"system": system, "c_M": c_M, "block": bid, "k": k, **rec})

        block_ps = n_rec * dt_ps
        gamma = n_tr / (n_oh * block_ps)

        for (fmin, fmax) in fit_windows:
            Dt, st, r2t, npt = D.fit_diffusion(msd, "msd_tot_A2", fmin, fmax)
            Dv, sv, r2v, _ = D.fit_diffusion(msd, "msd_veh_A2", fmin, fmax)
            Ds, ss, r2s, _ = D.fit_diffusion(msd, "msd_str_A2", fmin, fmax)
            Dc, sc, r2c, _ = D.fit_diffusion(msd, "cross_A2", fmin, fmax)
            D0 = gamma * jsq / 6.0 if np.isfinite(jsq) else np.nan
            diff_rows.append({
                "system": system, "c_M": c_M, "n_OH": n_oh, "block": bid,
                "fit_window": f"{fmin:g}:{fmax:g}", "fit_min_ps": fmin,
                "fit_max_ps": fmax, "n_fit_points": npt,
                "D_tot_A2_per_ps": Dt, "D_veh_A2_per_ps": Dv,
                "D_str_A2_per_ps": Ds, "D_cross_A2_per_ps": Dc,
                "D_sum_A2_per_ps": Dv + Ds + Dc,
                "D_closure_A2_per_ps": Dt - (Dv + Ds + Dc),
                "fit_R2_tot": r2t, "fit_R2_veh": r2v, "fit_R2_str": r2s,
                "fit_R2_cross": r2c,
                "exponent_tot": D.diffusive_exponent(msd, fmin, fmax, "msd_tot_A2"),
                "exponent_veh": D.diffusive_exponent(msd, fmin, fmax, "msd_veh_A2"),
                "exponent_str": D.diffusive_exponent(msd, fmin, fmax, "msd_str_A2"),
                "n_frames": n_rec, "n_transfers": n_tr, "block_time_ps": block_ps,
                "Gamma_raw_per_OH_ps": gamma, "jump_msq_A2": jsq,
                "D0_A2_per_ps": D0,
                "f_eff": Ds / D0 if np.isfinite(D0) and D0 != 0 else np.nan,
                "n_fallback_frames": n_fb,
            })
        f0 = fit_windows[0]
        sel = [r for r in diff_rows if r["block"] == bid
               and r["fit_window"] == f"{f0[0]:g}:{f0[1]:g}"]
        if sel:
            r = sel[-1]
            print(f"  block {bid:>2d}: Dtot={r['D_tot_A2_per_ps']:.5f} "
                  f"Dstr={r['D_str_A2_per_ps']:.5f} Dcross={r['D_cross_A2_per_ps']:+.5f} "
                  f"f_eff={r['f_eff']:.5f} n_exp={r['exponent_tot']:.3f} "
                  f"transfers={n_tr}", flush=True)

    for frame, symbols, coords in D.iter_xyz(xyz, n_atoms, True, max_frames):
        if O_idx is None:
            O_idx, H_idx, _K = D.species_indices(symbols)
            n_O = len(O_idx)
        Opos, Hpos = coords[O_idx], coords[H_idx]

        mask, h2o, counts, fb = D.assign_hydroxide(
            Opos, Hpos, box, n_oh, prm.oh_switch_r0, prm.oh_switch_a)
        if fb:
            fallback_total += 1

        bid, lf = frame // bframes, frame % bframes

        if lf == 0:
            if cur_block is not None:
                finish_block(cur_block, local, b_transfers, b_fallback)
            cur_block, local, b_transfers, b_fallback = bid, 0, 0, 0
            b_tot = np.empty((bframes, n_oh, 3))
            b_veh = np.empty((bframes, n_oh, 3))
            b_str = np.empty((bframes, n_oh, 3))
            b_jumps = [[] for _ in range(n_oh)]
            walker_o = np.sort(np.where(mask)[0]).astype(np.int64)
            walker_tot = np.zeros((n_oh, 3))
            walker_veh = np.zeros((n_oh, 3))
            walker_str = np.zeros((n_oh, 3))
            b_tot[0], b_veh[0], b_str[0] = walker_tot, walker_veh, walker_str
            local = 1
        else:
            removed = np.where(prev_mask & (~mask))[0]
            added = np.where(mask & (~prev_mask))[0]
            transfer = {}
            if len(removed) or len(added):
                pairs, mism = D.pair_events(removed, added, prev_O, Opos, box)
                if mism:
                    mismatch_total += 1
                for a, b, _d in pairs:
                    transfer[int(a)] = int(b)

            for w in range(n_oh):
                old_o = int(walker_o[w])
                if old_o in transfer:
                    new_o = transfer[old_o]
                    jv = D.jump_vectors(prev_O, Opos, old_o, new_o, box)
                    walker_o[w] = new_o
                    b_transfers += 1
                    transfers_total += 1
                    b_jumps[w].append(jv.dstr.copy())
                    dveh, dstr = jv.dveh, jv.dstr
                    if write_events:
                        ev_rows.append({
                            "system": system, "c_M": c_M, "block": bid,
                            "frame": frame, "walker": w,
                            "old_O": old_o, "new_O": new_o,
                            "dstr_x_A": dstr[0], "dstr_y_A": dstr[1], "dstr_z_A": dstr[2],
                            "dstr2_A2": float(np.dot(dstr, dstr)),
                            "dveh2_A2": float(np.dot(dveh, dveh)),
                            "cross_step_A2": float(2.0 * np.dot(dveh, dstr)),
                            "len_str_A": jv.len_str, "len_pre_A": jv.len_pre,
                            "cos_pre_post": jv.cos_pre_post})
                else:
                    dveh = D.mic(Opos[old_o] - prev_O[old_o], box)
                    dstr = np.zeros(3)
                walker_veh[w] += dveh
                walker_str[w] += dstr
                walker_tot[w] += dveh + dstr

            if fb:
                b_fallback += 1
            b_tot[local], b_veh[local], b_str[local] = walker_tot, walker_veh, walker_str
            local += 1

        prev_O, prev_mask = Opos.copy(), mask.copy()
        n_frames = frame + 1
        if progress and n_frames % progress == 0:
            print(f"  {system}: {n_frames:,} frames, {transfers_total:,} transfers",
                  flush=True)

    if cur_block is not None:
        finish_block(cur_block, local, b_transfers, b_fallback)

    nb = D.n_complete_blocks(n_frames, prm.block_ps, prm.saved_dt_fs)
    print(f"  {system}: {n_frames:,} frames, {nb} complete blocks, "
          f"{transfers_total:,} transfers, fallback {fallback_total:,} "
          f"({100 * fallback_total / max(n_frames, 1):.4f}%), mismatch {mismatch_total:,}",
          flush=True)

    diagnostics = pd.DataFrame([{
        "system": system, "c_M": c_M, "n_OH": n_oh, "n_frames": n_frames,
        "n_complete_blocks": nb, "n_transfers_all_frames": transfers_total,
        "n_fallback_frames": fallback_total,
        "fallback_fraction": fallback_total / max(n_frames, 1),
        "n_mismatch_frames": mismatch_total}])

    return {"msd": pd.DataFrame(msd_rows), "blocks": pd.DataFrame(diff_rows),
            "jumpcorr": pd.DataFrame(ck_rows), "diagnostics": diagnostics,
            "events": pd.DataFrame(ev_rows) if write_events else pd.DataFrame()}


def jump_stats(block_jumps: List[List[np.ndarray]], kmax: int):
    """<|dr|^2> and C_k for one block. Sequences never cross a block boundary."""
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
            out[k] = {"Ck": float(a.mean()),
                      "Ck_over_C0": float(a.mean() / C0) if C0 else np.nan,
                      "n_pairs": int(a.size)}
    return C0, out


# =============================================================================
# invariants
# =============================================================================

def build_invariants(blocks: pd.DataFrame, diagnostics: pd.DataFrame,
                     prm: D.Params, primary: str,
                     check_reference: bool = True) -> D.InvariantSet:
    inv = D.InvariantSet(STAGE)
    g = blocks[blocks["fit_window"] == primary] if len(blocks) else blocks

    def closure():
        if g.empty:
            return False, "no blocks"
        m = float(g["D_closure_A2_per_ps"].abs().max())
        return m < 1e-9, f"max |D_tot - (D_veh+D_str+D_cross)| = {m:.2e} A^2/ps"
    inv.add("closure_identity",
            "the decomposition is exact by construction", closure, fatal=True)

    def fitwin():
        ok, msgs = D.validate_fit_window(prm.fit_min_ps, prm.fit_max_ps, prm.lags_ps,
                                         prm.block_ps, raise_on_fail=False)
        n = int(np.sum((np.asarray(prm.lags_ps) >= prm.fit_min_ps)
                       & (np.asarray(prm.lags_ps) <= prm.fit_max_ps)))
        return ok, f"{n} lag points in {prm.fit_min_ps:g}:{prm.fit_max_ps:g} ps" \
                   + ("; " + msgs[0] if msgs else "")
    inv.add("fit_window_usable", "at least 3 lags, <=25% of block", fitwin, fatal=True)

    def fallback():
        if diagnostics.empty:
            return False, "no diagnostics"
        f = float(diagnostics["fallback_fraction"].max())
        return f < 1e-3, f"max identity-fallback fraction {f:.2e}"
    inv.add("identity_fallback_rare", "hard proton counting almost always works", fallback)

    def exponent():
        if g.empty or "exponent_tot" not in g:
            return False, "not computed"
        e = g.groupby("c_M")["exponent_tot"].mean()
        worst = float(e.min())
        txt = ", ".join(f"{c:g}M:{v:.2f}" for c, v in e.items())
        return worst > 0.8, f"MSD_tot log-log slope  {txt}"
    inv.add("diffusive_regime",
            "below 0.8 the fit window is sub-diffusive and D is effective only",
            exponent)

    # reference agreement, skipped where a swept parameter legitimately moves it
    agg = (g.groupby(["system", "c_M"])
             .agg(Gamma_raw=("Gamma_raw_per_OH_ps", "mean"),
                  jsq=("jump_msq_A2", "mean"),
                  D_str=("D_str_A2_per_ps", "mean"),
                  f_eff=("f_eff", "mean")).reset_index()) if len(g) else pd.DataFrame()

    for qty in ["Gamma_raw", "jsq", "D_str", "f_eff"]:
        def make(qty=qty):
            def chk():
                if not check_reference:
                    return True, "skipped (reference checks disabled for this run)"
                applies, why = D.reference_applies(qty, prm)
                if not applies:
                    return True, f"skipped ({why})"
                if agg.empty:
                    return False, "no data"
                bad = []
                for _, r in agg.iterrows():
                    ref = D.REFERENCE[qty].get(round(float(r["c_M"]), 2))
                    if ref is None:
                        continue
                    ok, msg = D.close_to(float(r[qty]), ref, tol_percent=1.0)
                    if not ok:
                        bad.append(f"{r['c_M']:g}M {msg}")
                return (not bad), ("all within 1%" if not bad else "; ".join(bad))
            return chk
        inv.add(f"reference_{qty}", f"{qty} reproduces the validated run",
                make(), fatal=(check_reference and qty in ("Gamma_raw", "jsq")))
    return inv


# =============================================================================
# main
# =============================================================================

def main() -> None:
    ap = argparse.ArgumentParser(
        description="Stage 1: identity-tracked defect transport decomposition.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--root", default=".")
    ap.add_argument("--systems", nargs="+", default=D.SYSTEM_ORDER)
    ap.add_argument("--trajectory-name", default="md_trajectory.xyz")
    ap.add_argument("--outdir", default="results/tables/stage1_transport")
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--progress", type=int, default=100000)
    ap.add_argument("--write-events", action="store_true")
    ap.add_argument("--alt-fit-window", action="store_true",
                    help="Also fit the SI comparison window (100-500 ps).")
    ap.add_argument("--no-reference-checks", action="store_true",
                    help="Disable comparison against the validated production "
                         "values. Intended for synthetic or truncated test runs. "
                         "Reference checks are also skipped automatically when "
                         "--max-frames is set, since a truncated trajectory "
                         "cannot reproduce full-length statistics.")
    D.Params.add_arguments(ap)
    args = ap.parse_args()

    prm = D.Params.from_args(args)
    windows = [(prm.fit_min_ps, prm.fit_max_ps)]
    if args.alt_fit_window:
        windows.append(D.FIT_WINDOW_ALT)
    primary = f"{windows[0][0]:g}:{windows[0][1]:g}"

    root = Path(args.root).resolve()
    base = Path(args.outdir)
    variant_dir = D.stage_outdir(base, prm)
    variant_dir.mkdir(parents=True, exist_ok=True)

    print("#" * 96)
    print(f"STAGE 1 — TRANSPORT DECOMPOSITION   (definitions v{D.__version__})")
    print("#" * 96)
    print(f"  variant tag : {prm.variant_tag()}"
          f"{'' if prm.is_canonical() else '   [NOT CANONICAL]'}")
    print(f"  output      : {variant_dir}/<system>/")
    print(f"  systems     : {args.systems}")
    if not prm.is_canonical():
        for k, v in sorted(prm.non_default().items()):
            print(f"      {k} = {v}")
    print("#" * 96, flush=True)

    # Each system writes into its OWN subdirectory. Array elements run
    # concurrently and previously all wrote <variant>/stage1_blocks.csv, so the
    # last job to finish silently overwrote the other five.
    parts: Dict[str, List[pd.DataFrame]] = {k: [] for k in
                                            ["msd", "blocks", "jumpcorr",
                                             "diagnostics", "events"]}
    for sysname in args.systems:
        sys_dir = D.stage_outdir(base, prm, sysname)
        sys_dir.mkdir(parents=True, exist_ok=True)
        res = analyse_system(sysname, root, args.trajectory_name, prm, windows,
                             sys_dir, args.max_frames, args.progress,
                             args.write_events)
        for k, v in res.items():
            if v is not None and not v.empty:
                path = sys_dir / f"stage1_{k}.csv"
                v.to_csv(path, index=False)
                print(f"  wrote {path}  rows={len(v):,}")
                parts[k].append(v)
        D.write_provenance(sys_dir, STAGE, prm,
                           {"system": sysname,
                            "fit_windows": [list(w) for w in windows]})

    merged = {k: D.order_by_system(pd.concat(v, ignore_index=True))
              for k, v in parts.items() if v}
    D.write_provenance(variant_dir, STAGE, prm,
                       {"systems": args.systems,
                        "fit_windows": [list(w) for w in windows],
                        "note": "per-system tables live in <variant>/<system>/"})

    check_ref = not (args.no_reference_checks or args.max_frames is not None)
    if not check_ref:
        why = ("--no-reference-checks" if args.no_reference_checks
               else f"--max-frames {args.max_frames}")
        print(f"\n  NOTE: reference checks disabled ({why}). These results must "
              f"not be used for the manuscript.")
    inv = build_invariants(merged.get("blocks", pd.DataFrame()),
                           merged.get("diagnostics", pd.DataFrame()), prm, primary,
                           check_reference=check_ref)
    inv.run(verbose=True)
    tag = "_".join(args.systems) if len(args.systems) <= 2 else f"{len(args.systems)}systems"
    inv.to_frame().to_csv(variant_dir / f"stage1_invariants_{tag}.csv", index=False)
    print(f"\nSTAGE 1 complete -> {variant_dir}/<system>/")


if __name__ == "__main__":
    main()
