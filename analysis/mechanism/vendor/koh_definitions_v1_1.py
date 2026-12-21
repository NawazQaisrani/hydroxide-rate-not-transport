#!/usr/bin/env python3
"""
definitions.py — STAGE 0 of the KOH hydroxide analysis pipeline.

THE SINGLE SOURCE OF TRUTH. Every stage imports from here. Nothing that touches
identity, pairing, jump vectors, blocks, fitting or cutoffs may be redefined in a
stage script; if a stage needs different behaviour it passes a parameter, it does
not reimplement.

This module exists because the project accumulated three different jump-vector
definitions, two block conventions and three fit windows across 38 scripts, and
the resulting inconsistencies were invisible until cross-validated.

CONTENTS
    Part 1  system metadata
    Part 2  geometry (MIC, unit vectors)
    Part 3  trajectory streaming
    Part 4  hydroxide identity
    Part 5  event pairing
    Part 6  jump vectors  <- all three conventions, explicitly named
    Part 7  blocks and statistics
    Part 8  MSD, lag grids, fit windows
    Part 9  local-environment cutoffs
    Part 10 invariants and benchmark registry
    Part 11 self-test

RUN THE SELF-TEST after any edit:
    python definitions.py --self-test
"""

from __future__ import annotations

import argparse
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

try:
    from scipy.spatial import cKDTree
    HAVE_SCIPY = True
except Exception:
    cKDTree = None
    HAVE_SCIPY = False

try:
    from scipy.optimize import linear_sum_assignment
    HAVE_SCIPY_OPT = True
except Exception:
    linear_sum_assignment = None
    HAVE_SCIPY_OPT = False

__version__ = "1.1.0"


# =============================================================================
# PART 1 — SYSTEM METADATA
# =============================================================================

SYSTEMS: Dict[str, Dict[str, float]] = {
    "1koh":  dict(c_M=0.56,  n_OH=1,  n_K=1,  n_H2O=98, box=14.4054, n_atoms=297, n_frames_hint=2029584),
    "2koh":  dict(c_M=1.13,  n_OH=2,  n_K=2,  n_H2O=96, box=14.3382, n_atoms=294, n_frames_hint=1452178),
    "4koh":  dict(c_M=2.32,  n_OH=4,  n_K=4,  n_H2O=92, box=14.2067, n_atoms=288, n_frames_hint=1684209),
    "10koh": dict(c_M=6.26,  n_OH=10, n_K=10, n_H2O=80, box=13.8452, n_atoms=270, n_frames_hint=2043193),
    "18koh": dict(c_M=12.25, n_OH=18, n_K=18, n_H2O=64, box=13.4644, n_atoms=246, n_frames_hint=2043503),
    "25koh": dict(c_M=17.89, n_OH=25, n_K=25, n_H2O=50, box=13.2359, n_atoms=225, n_frames_hint=2043498),
}
SYSTEM_ORDER: List[str] = ["1koh", "2koh", "4koh", "10koh", "18koh", "25koh"]
CONCENTRATIONS: List[float] = [SYSTEMS[s]["c_M"] for s in SYSTEM_ORDER]


def system_meta(system: str) -> Dict[str, float]:
    if system not in SYSTEMS:
        raise KeyError(f"Unknown system {system!r}. Known: {SYSTEM_ORDER}")
    return SYSTEMS[system]


def order_by_system(df: pd.DataFrame) -> pd.DataFrame:
    """Sort any table into the canonical concentration order."""
    if df is None or df.empty or "system" not in df.columns:
        return df
    d = df.copy()
    d["_o"] = d["system"].map({s: i for i, s in enumerate(SYSTEM_ORDER)}).fillna(999)
    cols = ["_o"] + [c for c in ["c_M", "block", "fate", "k", "lag_ps", "tau_core_fs"]
                     if c in d.columns]
    return d.sort_values(cols).drop(columns="_o").reset_index(drop=True)


# =============================================================================
# PART 2 — GEOMETRY  (D2)
# =============================================================================

def mic(delta: np.ndarray, box: float) -> np.ndarray:
    """Minimum-image displacement, cubic cell of edge `box`. D2."""
    return delta - box * np.rint(delta / box)


def unit_vector(v: np.ndarray) -> Tuple[np.ndarray, float]:
    n = float(np.sqrt(np.sum(v * v)))
    if n < 1e-12:
        return np.zeros(3, dtype=float), 0.0
    return v / n, n


def cos_between(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na < 1e-12 or nb < 1e-12:
        return float("nan")
    return float(np.dot(a, b) / (na * nb))


# =============================================================================
# PART 3 — TRAJECTORY STREAMING  (D1)
# =============================================================================

SAVED_DT_FS: float = 5.0          # MD step 0.5 fs, saved every 10 steps


def iter_xyz(path: Path, n_atoms_expected: Optional[int] = None,
             need_h: bool = True, max_frames: Optional[int] = None):
    """
    Stream an XYZ trajectory.

    Yields (frame_index, symbols_or_None, coords). Symbols are returned on the
    first frame only; callers cache the index arrays.
    """
    path = Path(path)
    with path.open("r") as f:
        frame = 0
        nat_ref = None
        while True:
            line = f.readline()
            if not line:
                break
            line = line.strip()
            if not line:
                continue
            nat = int(line)
            if nat_ref is None:
                nat_ref = nat
                if n_atoms_expected is not None and nat != n_atoms_expected:
                    raise RuntimeError(
                        f"{path}: expected {n_atoms_expected} atoms, found {nat}")
            elif nat != nat_ref:
                raise RuntimeError(f"{path}: atom count changed at frame {frame}")
            f.readline()

            coords = np.empty((nat, 3), dtype=np.float64)
            if frame == 0:
                symbols = []
                for i in range(nat):
                    p = f.readline().split()
                    symbols.append(p[0])
                    coords[i] = (float(p[1]), float(p[2]), float(p[3]))
                yield frame, np.asarray(symbols), coords
            else:
                for i in range(nat):
                    p = f.readline().split()
                    coords[i] = (float(p[1]), float(p[2]), float(p[3]))
                yield frame, None, coords
            frame += 1
            if max_frames is not None and frame >= max_frames:
                break


def species_indices(symbols: np.ndarray, cation: str = "K"):
    return (np.where(symbols == "O")[0],
            np.where(symbols == "H")[0],
            np.where(symbols == cation)[0])


# =============================================================================
# PART 4 — HYDROXIDE IDENTITY  (D3)
# =============================================================================

OH_SWITCH_R0: float = 1.25        # A, O-H RDF first minimum 1.27 A
OH_SWITCH_A: float = 0.05         # A, switching width


def assign_hydroxide(Opos: np.ndarray, Hpos: np.ndarray, box: float, n_oh: int,
                     r0: float = OH_SWITCH_R0, a: float = OH_SWITCH_A):
    """
    Hydroxide identity by nearest-O proton counting, with smooth fallback. D3.

    Returns (oh_mask, h_to_o, counts, used_fallback). |D(t)| == n_oh is enforced,
    never assumed, and fallback frames are reported so they can be counted.
    """
    nO = len(Opos)
    if HAVE_SCIPY:
        tree = cKDTree(np.mod(Opos, box), boxsize=box)
        _d, h_to_o = tree.query(np.mod(Hpos, box), k=1)
        h_to_o = np.asarray(h_to_o, dtype=np.int32)
    else:
        d = mic(Hpos[:, None, :] - Opos[None, :, :], box)
        h_to_o = np.argmin(np.sum(d * d, axis=2), axis=1).astype(np.int32)

    counts = np.bincount(h_to_o, minlength=nO).astype(np.int16)
    hard = np.where(counts == 1)[0]
    fallback = False
    if len(hard) == n_oh:
        oh_idx = np.sort(hard.astype(np.int64))
    else:
        fallback = True
        d = mic(Hpos[:, None, :] - Opos[None, :, :], box)
        r = np.sqrt(np.sum(d * d, axis=2))
        x = np.clip((r - r0) / a, -60.0, 60.0)
        hchar = 2.0 - np.sum(1.0 / (1.0 + np.exp(x)), axis=0)
        oh_idx = np.sort(np.argsort(hchar)[-n_oh:].astype(np.int64))

    oh_mask = np.zeros(nO, dtype=bool)
    oh_mask[oh_idx] = True
    return oh_mask, h_to_o, counts, fallback


# =============================================================================
# PART 5 — EVENT PAIRING  (D4)
# =============================================================================

def pair_events(removed: Sequence[int], added: Sequence[int],
                Opos_prev: np.ndarray, Opos_cur: np.ndarray, box: float):
    """
    Pair disappearing to appearing hydroxide sites. D4.

    Global assignment minimising the total SQUARED minimum-image O-O
    displacement (Hungarian); greedy nearest-pair only without SciPy.

    A count mismatch is REPORTED, never raised: aborting a multi-day job on one
    ambiguous frame is worse than pairing the common subset.

    Returns (pairs, mismatch) with pairs = [(old_o, new_o, distance), ...].
    """
    removed = np.asarray(removed, dtype=np.int64)
    added = np.asarray(added, dtype=np.int64)
    mismatch = len(removed) != len(added)
    if len(removed) == 0 or len(added) == 0:
        return [], mismatch
    n = min(len(removed), len(added))

    d2 = np.empty((len(removed), len(added)), dtype=float)
    for i, r in enumerate(removed):
        dr = mic(Opos_cur[added] - Opos_prev[r], box)
        d2[i] = np.sum(dr * dr, axis=1)

    if HAVE_SCIPY_OPT:
        rr, cc = linear_sum_assignment(d2)
        pairs = [(int(removed[i]), int(added[j]), float(math.sqrt(d2[i, j])))
                 for i, j in zip(rr, cc)]
        return pairs[:n], mismatch

    cand = sorted((float(d2[i, j]), i, j)
                  for i in range(len(removed)) for j in range(len(added)))
    ui, uj, out = set(), set(), []
    for val, i, j in cand:
        if i in ui or j in uj:
            continue
        out.append((int(removed[i]), int(added[j]), float(math.sqrt(val))))
        ui.add(i); uj.add(j)
        if len(out) == n:
            break
    return out, mismatch


# =============================================================================
# PART 6 — JUMP VECTORS  (D5)  *** the definition that kept breaking ***
# =============================================================================

@dataclass
class JumpVectors:
    """
    All jump-vector conventions for one event A -> B, computed together.

    dstr  = r_B(t+dt) - r_A(t+dt)   CANONICAL structural jump. Both oxygens at
                                    the post-transfer frame. Everything entering
                                    transport uses this.
    dveh  = r_A(t+dt) - r_A(t)      vehicular increment of the OLD carrier during
                                    the transfer step. The old carrier leaves the
                                    vehicular coordinate immediately after.
    dtot  = dveh + dstr             total defect increment, = r_B(t+dt) - r_A(t)
    dpre  = r_B(t) - r_A(t)         PRE-EVENT separation. Both oxygens at the
                                    pre-transfer frame. Appropriate for cones and
                                    other descriptors evaluated on frame t.

    u_post / u_pre are the corresponding unit vectors. Structural descriptors are
    reported under BOTH so the convention becomes a measured robustness check
    rather than an arbitrary choice.
    """
    dstr: np.ndarray
    dveh: np.ndarray
    dtot: np.ndarray
    dpre: np.ndarray
    u_post: np.ndarray
    u_pre: np.ndarray
    len_str: float
    len_pre: float
    cos_pre_post: float


def jump_vectors(Opos_prev: np.ndarray, Opos_cur: np.ndarray,
                 old_o: int, new_o: int, box: float) -> JumpVectors:
    """Compute every jump-vector convention for one event. D5."""
    dstr = mic(Opos_cur[new_o] - Opos_cur[old_o], box)
    dveh = mic(Opos_cur[old_o] - Opos_prev[old_o], box)
    dtot = dveh + dstr
    dpre = mic(Opos_prev[new_o] - Opos_prev[old_o], box)
    u_post, len_str = unit_vector(dstr)
    u_pre, len_pre = unit_vector(dpre)
    return JumpVectors(dstr, dveh, dtot, dpre, u_post, u_pre,
                       len_str, len_pre, cos_between(dstr, dpre))


CONE_CONVENTIONS: Tuple[str, str] = ("post", "pre")


def cone_axis(jv: JumpVectors, convention: str) -> np.ndarray:
    if convention == "post":
        return jv.u_post
    if convention == "pre":
        return jv.u_pre
    raise ValueError(f"convention must be one of {CONE_CONVENTIONS}, got {convention!r}")


# =============================================================================
# PART 7 — BLOCKS AND STATISTICS  (D7)
# =============================================================================

BLOCK_PS: float = 1000.0


def block_frames(block_ps: float = BLOCK_PS, saved_dt_fs: float = SAVED_DT_FS) -> int:
    n = block_ps * 1000.0 / saved_dt_fs
    if abs(n - round(n)) > 1e-9:
        raise ValueError(f"block_ps={block_ps} is not a whole number of {saved_dt_fs} fs frames")
    return int(round(n))


def n_complete_blocks(n_frames: int, block_ps: float = BLOCK_PS,
                      saved_dt_fs: float = SAVED_DT_FS) -> int:
    """Complete blocks only. The terminal partial block is ALWAYS discarded. D7."""
    return int(n_frames // block_frames(block_ps, saved_dt_fs))


def frames_to_fs(n: int, saved_dt_fs: float = SAVED_DT_FS) -> float:
    return n * saved_dt_fs


def require_whole_frames(value_fs: float, label: str,
                         saved_dt_fs: float = SAVED_DT_FS) -> int:
    """Every time constant must be a whole number of saved frames. D1."""
    f = value_fs / saved_dt_fs
    if abs(f - round(f)) > 1e-9:
        raise SystemExit(f"ERROR: {label} = {value_fs} fs is not a whole number of "
                         f"{saved_dt_fs} fs frames.")
    return int(round(f))


def sem(x: Sequence[float]) -> float:
    a = np.asarray(x, dtype=float)
    a = a[np.isfinite(a)]
    if a.size == 0:
        return float("nan")
    if a.size == 1:
        return 0.0
    return float(np.std(a, ddof=1) / math.sqrt(a.size))


def mean_sem_n(x: Sequence[float]) -> Tuple[float, float, int]:
    a = np.asarray(x, dtype=float)
    a = a[np.isfinite(a)]
    if a.size == 0:
        return float("nan"), float("nan"), 0
    return float(np.mean(a)), sem(a), int(a.size)


def block_means(df: pd.DataFrame, group_cols: List[str],
                value_cols: List[str]) -> pd.DataFrame:
    """Stage 1 of the two-stage reduction: one record per (group, block). D7."""
    if df is None or df.empty:
        return pd.DataFrame()
    use = [c for c in value_cols if c in df.columns]
    if not use:
        return pd.DataFrame()
    rows = []
    for keys, g in df.groupby(group_cols + ["block"], dropna=False, sort=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        rec = dict(zip(group_cols + ["block"], keys))
        rec["n_rows_block"] = int(len(g))
        for c in use:
            rec[c] = pd.to_numeric(g[c], errors="coerce").mean()
        rows.append(rec)
    return pd.DataFrame(rows)


def across_blocks(bdf: pd.DataFrame, group_cols: List[str],
                  value_cols: List[str]) -> pd.DataFrame:
    """Stage 2: mean and SEM across block records. D7."""
    if bdf is None or bdf.empty:
        return pd.DataFrame()
    use = [c for c in value_cols if c in bdf.columns]
    rows = []
    for keys, g in bdf.groupby(group_cols, dropna=False, sort=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        rec = dict(zip(group_cols, keys))
        rec["n_blocks"] = int(g["block"].nunique())
        rec["n_rows_total"] = int(g["n_rows_block"].sum())
        for c in use:
            m, s, n = mean_sem_n(g[c].values)
            rec[f"{c}_mean"], rec[f"{c}_sem"], rec[f"{c}_nblocks"] = m, s, n
        rows.append(rec)
    return pd.DataFrame(rows)


def ratio_with_error(a: float, sa: float, b: float, sb: float) -> Tuple[float, float]:
    """Ratio a/b with relative errors added in quadrature. D7."""
    if not np.isfinite(a) or not np.isfinite(b) or b == 0:
        return float("nan"), float("nan")
    r = a / b
    if not (np.isfinite(sa) and np.isfinite(sb)):
        return r, float("nan")
    return r, r * math.sqrt((sa / a) ** 2 + (sb / b) ** 2)


# =============================================================================
# PART 8 — MSD, LAG GRIDS, FIT WINDOWS  (D8)
# =============================================================================

LAGS_PS: List[float] = [1, 2, 5, 10, 15, 20, 30, 40, 50, 70, 100, 150, 200, 300, 400, 500]
FIT_WINDOW: Tuple[float, float] = (10.0, 100.0)      # adopted primary window
FIT_WINDOW_ALT: Tuple[float, float] = (100.0, 500.0)  # SI robustness comparison
MIN_FIT_POINTS: int = 3
MAX_FIT_FRACTION: float = 0.25


def validate_fit_window(fit_min: float, fit_max: float,
                        lags_ps: Sequence[float] = LAGS_PS,
                        block_ps: float = BLOCK_PS,
                        min_points: int = MIN_FIT_POINTS,
                        max_fraction: float = MAX_FIT_FRACTION,
                        raise_on_fail: bool = True) -> Tuple[bool, List[str]]:
    """
    Refuse a window that cannot produce a fit. D8.

    The original code returned NaN silently when a window held fewer than three
    lag points, which is exactly what the 10-30 ps window both drafts described
    did on the grid [1,2,5,10,20,50,...]. That window never existed.
    """
    lags = np.asarray(lags_ps, dtype=float)
    inside = lags[(lags >= fit_min) & (lags <= fit_max)]
    msgs: List[str] = []
    ok = True
    if len(inside) < min_points:
        ok = False
        msgs.append(f"window {fit_min:g}:{fit_max:g} ps holds {len(inside)} lag point(s); "
                    f"{min_points} required. In-window lags: {sorted(inside.tolist())}")
    if fit_max > max_fraction * block_ps:
        msgs.append(f"WARNING: window {fit_min:g}:{fit_max:g} ps reaches "
                    f"{100 * fit_max / block_ps:.0f}% of the {block_ps:g} ps block; "
                    f"time origins are heavily overlapped "
                    f"(recommended max {100 * max_fraction:.0f}%)")
    if not ok and raise_on_fail:
        raise SystemExit("ERROR: unusable fit window.\n  " + "\n  ".join(msgs))
    return ok, msgs


def msd_from_positions(pos: np.ndarray, dt_ps: float,
                       lags_ps: Sequence[float] = LAGS_PS) -> pd.DataFrame:
    """
    Lag-resolved MSD with time-origin averaging. D8.

    pos: (n_frames, n_walkers, 3) cumulative, already unwrapped.
    """
    n_frames = pos.shape[0]
    rows = []
    for lag_ps in lags_ps:
        lag = int(round(float(lag_ps) / dt_ps))
        if lag < 1 or lag >= n_frames:
            continue
        d = pos[lag:] - pos[:-lag]
        rows.append({"lag_ps": float(lag_ps), "lag_frames": lag,
                     "msd_A2": float(np.mean(np.sum(d * d, axis=2))),
                     "n_origins": int((n_frames - lag) * pos.shape[1])})
    return pd.DataFrame(rows)


def fit_diffusion(msd: pd.DataFrame, y_col: str = "msd_A2",
                  fit_min: float = FIT_WINDOW[0], fit_max: float = FIT_WINDOW[1],
                  min_points: int = MIN_FIT_POINTS, dim: int = 3):
    """Linear fit of MSD vs lag; D = slope/(2*dim). Returns (D, slope, r2, n)."""
    if msd is None or msd.empty:
        return float("nan"), float("nan"), float("nan"), 0
    g = msd[(msd["lag_ps"] >= fit_min) & (msd["lag_ps"] <= fit_max)
            & np.isfinite(msd[y_col])]
    if len(g) < min_points:
        return float("nan"), float("nan"), float("nan"), len(g)
    x = g["lag_ps"].values.astype(float)
    y = g[y_col].values.astype(float)
    slope, intercept = np.polyfit(x, y, 1)
    res = y - (slope * x + intercept)
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - float(np.sum(res ** 2)) / ss_tot if ss_tot > 0 else float("nan")
    return float(slope / (2 * dim)), float(slope), r2, len(g)


def parse_window(w: str) -> Tuple[float, float]:
    """'10:100' -> (10.0, 100.0)."""
    lo, hi = str(w).split(":")
    return float(lo), float(hi)


def sort_windows(windows: Iterable[str]) -> List[str]:
    """
    Sort fit-window labels NUMERICALLY.

    Sorting them as strings puts '100:500' before '10:100', because ':' (58)
    sorts after '0' (48). That silently selected the wrong primary window.
    """
    return sorted(set(str(w) for w in windows), key=parse_window)


def default_window_label(prm: Optional["Params"] = None) -> str:
    """Canonical primary-window label, e.g. '10:100'."""
    lo, hi = (prm.fit_min_ps, prm.fit_max_ps) if prm is not None else FIT_WINDOW
    return f"{lo:g}:{hi:g}"


def choose_primary_window(windows: Iterable[str],
                          prm: Optional["Params"] = None,
                          requested: Optional[str] = None) -> str:
    """
    Pick the primary window: an explicit request, else the parameter set's own
    window if present, else the numerically smallest. Never a string sort.
    """
    avail = sort_windows(windows)
    if not avail:
        raise SystemExit("no fit windows present in the data")
    if requested:
        if requested not in avail:
            raise SystemExit(f"window {requested!r} not in data; available {avail}")
        return requested
    want = default_window_label(prm)
    return want if want in avail else avail[0]


def diffusive_exponent(msd: pd.DataFrame, lo_ps: float, hi_ps: float,
                       y_col: str = "msd_A2") -> float:
    """
    log-log slope of the MSD. 1.0 is diffusive, below 1 is sub-diffusive.

    Worth reporting: at 17.89 M this is 0.69 over 10-100 ps, so the reported D is
    an effective coefficient over the stated window, not a converged constant.
    """
    if msd is None or msd.empty:
        return float("nan")
    g = msd[(msd["lag_ps"] >= lo_ps) & (msd["lag_ps"] <= hi_ps) & (msd[y_col] > 0)]
    if len(g) < 2:
        return float("nan")
    return float(np.polyfit(np.log(g["lag_ps"].values), np.log(g[y_col].values), 1)[0])


# =============================================================================
# PART 9 — LOCAL ENVIRONMENT CUTOFFS  (D11)
# =============================================================================

HB_OO_CUT: float = 3.30           # O-O RDF first minimum
HB_ANGLE_CUT: float = 130.0       # degrees
K_CONTACT_CUT: float = 3.80
OHOH_CONTACT_CUT: float = 4.50
LOCAL_SHELL_CUT: float = 4.50     # local composition shell
CONE_CUT: float = 4.50
CONE_HALF_ANGLE: float = 60.0     # cos = 0.5
CAGE_CUT: float = 5.50
POPULATION_STRIDE: int = 20       # frames = 100 fs
COMMITMENT_PS: float = 1.0

WATER_SHELLS: List[float] = [3.3, 4.5, 5.5]
K_SHELLS: List[float] = [3.8, 4.7, 5.5]
OHOH_SHELLS: List[float] = [4.5, 5.5]

CUTOFF_PROVENANCE: Dict[str, str] = {
    "HB_OO_CUT": "O-O RDF first minimum (stage 0b, script 11)",
    "HB_ANGLE_CUT": "standard geometric H-bond criterion",
    "K_CONTACT_CUT": "K-O RDF first-minimum range",
    "OHOH_CONTACT_CUT": "OH-OH RDF first-minimum range",
    "OH_SWITCH_R0": "O-H RDF first minimum 1.27 A",
    "CONE_HALF_ANGLE": "cos threshold 0.5",
    "CAGE_CUT": "first solvation shell outer edge",
}


def hbond_mask(Opos, Hpos, h_to_o, counts, acceptor_o: int, box: float,
               oo_cut: float = HB_OO_CUT, angle_cut: float = HB_ANGLE_CUT) -> int:
    """Count water-donor hydrogen bonds accepted by one oxygen. D11."""
    water_h = counts[h_to_o] == 2
    if not np.any(water_h):
        return 0
    donor_o = h_to_o[water_h]
    H = Hpos[water_h]
    Od = Opos[donor_o]
    Oa = Opos[acceptor_o]

    dOO = mic(Oa[None, :] - Od, box)
    near = np.sqrt(np.sum(dOO * dOO, axis=1)) < oo_cut
    if not np.any(near):
        return 0
    H, Od = H[near], Od[near]

    v_d = mic(Od - H, box)
    v_a = mic(Oa[None, :] - H, box)
    nd = np.sqrt(np.sum(v_d * v_d, axis=1))
    na = np.sqrt(np.sum(v_a * v_a, axis=1))
    ok = (nd > 1e-12) & (na > 1e-12)
    if not np.any(ok):
        return 0
    cosang = np.sum(v_d[ok] * v_a[ok], axis=1) / (nd[ok] * na[ok])
    return int(np.sum(cosang < math.cos(math.radians(angle_cut))))



# =============================================================================
# PART 9b — TUNABLE PARAMETER SET, VARIANT TAGGING AND PROVENANCE
# =============================================================================
#
# Every value above is a DEFAULT, not a constant. Robustness requires sweeping
# them. Two dangers follow, and both are handled here:
#
#   1. A sweep that writes to the production output directory silently destroys
#      the canonical numbers. Every Params carries a `variant_tag()`; stages put
#      their output in <outdir>/<tag>/ so a sweep can never overwrite canonical.
#   2. A sweep triggers spurious invariant failures. Changing the commitment time
#      must not be reported as "Gamma disagrees with Stage 1" -- Gamma does not
#      depend on it. PARAM_AFFECTS records which quantities each parameter can
#      legitimately move, so reference checks are skipped only where they no
#      longer apply.

@dataclass
class Params:
    """Complete tunable parameter set. Defaults are the canonical values."""
    # time and blocks
    saved_dt_fs: float = SAVED_DT_FS
    block_ps: float = BLOCK_PS
    commitment_ps: float = COMMITMENT_PS
    population_stride: int = POPULATION_STRIDE
    # identity
    oh_switch_r0: float = OH_SWITCH_R0
    oh_switch_a: float = OH_SWITCH_A
    # transport
    fit_min_ps: float = FIT_WINDOW[0]
    fit_max_ps: float = FIT_WINDOW[1]
    lags_ps: Tuple[float, ...] = tuple(LAGS_PS)
    kmax: int = 30
    # local environment
    hb_oo_cut: float = HB_OO_CUT
    hb_angle_cut: float = HB_ANGLE_CUT
    k_contact_cut: float = K_CONTACT_CUT
    ohoh_contact_cut: float = OHOH_CONTACT_CUT
    local_shell_cut: float = LOCAL_SHELL_CUT
    cone_cut: float = CONE_CUT
    cone_half_angle: float = CONE_HALF_ANGLE
    cage_cut: float = CAGE_CUT
    # coring
    tau_core_fs: Tuple[float, ...] = (0.0, 10.0, 25.0, 50.0, 100.0, 200.0, 500.0)

    # ---- introspection ---------------------------------------------------
    def to_dict(self) -> Dict[str, object]:
        out = {}
        for k, v in self.__dict__.items():
            out[k] = list(v) if isinstance(v, tuple) else v
        return out

    def non_default(self) -> Dict[str, object]:
        base = Params()
        return {k: v for k, v in self.__dict__.items() if getattr(base, k) != v}

    def is_canonical(self) -> bool:
        return not self.non_default()

    def parameter_digest(self) -> str:
        """Stable SHA256 digest of the complete resolved parameter set."""
        import hashlib
        import json
        payload = json.dumps(self.to_dict(), sort_keys=True,
                             separators=(",", ":"), allow_nan=False)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def variant_tag(self) -> str:
        """
        Directory-safe label. ``canonical`` when nothing is changed.

        Scalar tags retain the v1.0 naming scheme for backward compatibility.
        Sequence-valued parameters encode their values when short and otherwise
        include a content hash. Different sweeps can therefore never alias merely
        because they contain the same number of values.
        """
        nd = self.non_default()
        if not nd:
            return "canonical"
        short = {"commitment_ps": "tc", "local_shell_cut": "shell", "cage_cut": "cage",
                 "cone_cut": "cone", "cone_half_angle": "cang", "hb_oo_cut": "hboo",
                 "hb_angle_cut": "hbang", "k_contact_cut": "kcut",
                 "ohoh_contact_cut": "ohcut", "fit_min_ps": "fmin",
                 "fit_max_ps": "fmax", "block_ps": "blk", "kmax": "kmax",
                 "oh_switch_r0": "r0", "oh_switch_a": "swa",
                 "population_stride": "popstride", "tau_core_fs": "tau",
                 "lags_ps": "lags"}

        def scalar_token(value: object) -> str:
            if isinstance(value, float):
                text = f"{value:g}"
            else:
                text = str(value)
            return (text.replace("+", "")
                        .replace("-", "m")
                        .replace(".", "p")
                        .replace("/", "-"))

        bits = []
        for key in sorted(nd):
            value = nd[key]
            name = short.get(key, key)
            if isinstance(value, (list, tuple)):
                values = [scalar_token(x) for x in value]
                encoded = "-".join(values)
                if len(values) <= 6 and len(encoded) <= 48:
                    bits.append(f"{name}{encoded}")
                else:
                    import hashlib
                    import json
                    payload = json.dumps(list(value), separators=(",", ":"),
                                         allow_nan=False)
                    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]
                    bits.append(f"{name}{len(values)}-{digest}")
            elif isinstance(value, float) and value == int(value):
                bits.append(f"{name}{int(value)}")
            else:
                bits.append(f"{name}{value}")
        return "_".join(bits)

    def validate(self) -> None:
        """Fail before compute, not after."""
        require_whole_frames(self.commitment_ps * 1000.0, "commitment time", self.saved_dt_fs)
        for t in self.tau_core_fs:
            require_whole_frames(t, "tau_core", self.saved_dt_fs)
        block_frames(self.block_ps, self.saved_dt_fs)
        validate_fit_window(self.fit_min_ps, self.fit_max_ps, self.lags_ps,
                            self.block_ps, raise_on_fail=True)
        if self.cone_half_angle <= 0 or self.cone_half_angle >= 180:
            raise SystemExit(f"ERROR: cone_half_angle={self.cone_half_angle} out of range")
        if self.cage_cut < self.local_shell_cut:
            print(f"WARNING: cage_cut ({self.cage_cut}) < local_shell_cut "
                  f"({self.local_shell_cut}); the cage is inside the composition shell.")

    # ---- CLI -------------------------------------------------------------
    @staticmethod
    def add_arguments(ap: argparse.ArgumentParser) -> None:
        d = Params()
        g = ap.add_argument_group("tunable parameters (defaults are canonical)")
        g.add_argument("--saved-dt-fs", type=float, default=d.saved_dt_fs)
        g.add_argument("--block-ps", type=float, default=d.block_ps)
        g.add_argument("--commitment-ps", type=float, default=d.commitment_ps)
        g.add_argument("--population-stride", type=int, default=d.population_stride)
        g.add_argument("--oh-switch-r0", type=float, default=d.oh_switch_r0)
        g.add_argument("--oh-switch-a", type=float, default=d.oh_switch_a)
        g.add_argument("--fit-min-ps", type=float, default=d.fit_min_ps)
        g.add_argument("--fit-max-ps", type=float, default=d.fit_max_ps)
        g.add_argument("--lags-ps", nargs="+", type=float, default=list(d.lags_ps))
        g.add_argument("--kmax", type=int, default=d.kmax)
        g.add_argument("--hb-oo-cut", type=float, default=d.hb_oo_cut)
        g.add_argument("--hb-angle-cut", type=float, default=d.hb_angle_cut)
        g.add_argument("--k-contact-cut", type=float, default=d.k_contact_cut)
        g.add_argument("--ohoh-contact-cut", type=float, default=d.ohoh_contact_cut)
        g.add_argument("--local-shell-cut", type=float, default=d.local_shell_cut)
        g.add_argument("--cone-cut", type=float, default=d.cone_cut)
        g.add_argument("--cone-half-angle", type=float, default=d.cone_half_angle)
        g.add_argument("--cage-cut", type=float, default=d.cage_cut)
        g.add_argument("--tau-core-fs", nargs="+", type=float, default=list(d.tau_core_fs))

    @staticmethod
    def from_args(a: argparse.Namespace) -> "Params":
        p = Params(
            saved_dt_fs=a.saved_dt_fs, block_ps=a.block_ps,
            commitment_ps=a.commitment_ps, population_stride=a.population_stride,
            oh_switch_r0=a.oh_switch_r0, oh_switch_a=a.oh_switch_a,
            fit_min_ps=a.fit_min_ps, fit_max_ps=a.fit_max_ps,
            lags_ps=tuple(a.lags_ps), kmax=a.kmax,
            hb_oo_cut=a.hb_oo_cut, hb_angle_cut=a.hb_angle_cut,
            k_contact_cut=a.k_contact_cut, ohoh_contact_cut=a.ohoh_contact_cut,
            local_shell_cut=a.local_shell_cut, cone_cut=a.cone_cut,
            cone_half_angle=a.cone_half_angle, cage_cut=a.cage_cut,
            tau_core_fs=tuple(a.tau_core_fs))
        p.validate()
        return p


# Which reference quantities each parameter may legitimately change. Used so a
# deliberate sweep does not raise a false alarm about disagreeing with Stage 1.
PARAM_AFFECTS: Dict[str, Tuple[str, ...]] = {
    "saved_dt_fs":       ("Gamma_raw", "jsq", "D_str", "f_eff", "C1_over_C0"),
    "block_ps":          ("D_str", "f_eff"),
    "oh_switch_r0":      ("Gamma_raw", "jsq", "D_str", "f_eff", "C1_over_C0"),
    "oh_switch_a":       ("Gamma_raw", "jsq", "D_str", "f_eff", "C1_over_C0"),
    "fit_min_ps":        ("D_str", "f_eff"),
    "fit_max_ps":        ("D_str", "f_eff"),
    "lags_ps":           ("D_str", "f_eff"),
    # these move fates and structural descriptors but NOT transport
    "commitment_ps":     (),
    "population_stride": (),
    "hb_oo_cut":         (),
    "hb_angle_cut":      (),
    "k_contact_cut":     (),
    "ohoh_contact_cut":  (),
    "local_shell_cut":   (),
    "cone_cut":          (),
    "cone_half_angle":   (),
    "cage_cut":          (),
    "kmax":              (),
    "tau_core_fs":       (),
}


def reference_applies(quantity: str, params: "Params") -> Tuple[bool, str]:
    """
    Should a reference check for `quantity` be enforced under these parameters?

    Returns (applies, reason). A commitment-time sweep, for instance, must not be
    reported as Gamma disagreeing with Stage 1.
    """
    changed = params.non_default()
    culprits = [k for k in changed if quantity in PARAM_AFFECTS.get(k, ())]
    if culprits:
        return False, f"not enforced: {', '.join(sorted(culprits))} changed"
    return True, "enforced"


def write_provenance(outdir: Path, stage: str, params: "Params",
                     extra: Optional[Dict[str, object]] = None) -> Path:
    """
    Record the resolved parameters, source identity and runtime environment beside
    every stage output. The file is written atomically so an interrupted job cannot
    leave a partially written provenance record.
    """
    import hashlib
    import json
    import platform
    import socket
    from datetime import datetime, timezone

    try:
        import scipy
        scipy_version = scipy.__version__
    except Exception:
        scipy_version = None

    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    source = Path(__file__).resolve()
    rec = {
        "stage": stage,
        "definitions_version": __version__,
        "definitions_path": str(source),
        "definitions_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "parameter_sha256": params.parameter_digest(),
        "variant_tag": params.variant_tag(),
        "canonical": params.is_canonical(),
        "non_default": {k: (list(v) if isinstance(v, tuple) else v)
                        for k, v in params.non_default().items()},
        "parameters": params.to_dict(),
        "runtime": {
            "hostname": socket.gethostname(),
            "python_executable": sys.executable,
            "python_version": sys.version.replace("\n", " "),
            "platform": platform.platform(),
            "numpy_version": np.__version__,
            "pandas_version": pd.__version__,
            "scipy_version": scipy_version,
        },
        "written_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    if extra:
        rec.update(extra)
    path = outdir / "provenance.json"
    tmp = outdir / ".provenance.json.tmp"
    tmp.write_text(json.dumps(rec, indent=2, sort_keys=True) + "\n")
    tmp.replace(path)
    return path


def stage_outdir(base: Path, params: "Params", system: Optional[str] = None) -> Path:
    """
    <base>/<variant_tag>[/<system>]. Canonical output never collides with a sweep.
    """
    p = Path(base) / params.variant_tag()
    if system:
        p = p / system
    return p


# =============================================================================
# PART 10 — INVARIANTS AND BENCHMARK REGISTRY  (D12)
# =============================================================================

@dataclass
class Invariant:
    """
    A named check a stage must satisfy. Re-evaluated on every run, so changing a
    parameter and rerunning automatically re-validates rather than silently
    producing numbers that no longer agree with the other stages.
    """
    name: str
    description: str
    check: Callable[[], Tuple[bool, str]]
    fatal: bool = False


class InvariantSet:
    def __init__(self, stage: str):
        self.stage = stage
        self.items: List[Invariant] = []
        self.results: List[Tuple[str, bool, str, bool]] = []

    def add(self, name: str, description: str, check, fatal: bool = False):
        self.items.append(Invariant(name, description, check, fatal))

    def run(self, verbose: bool = True) -> bool:
        ok_all = True
        if verbose:
            print("\n" + "=" * 78)
            print(f"INVARIANTS — {self.stage}")
            print("=" * 78)
        for inv in self.items:
            try:
                ok, msg = inv.check()
            except Exception as exc:                     # a broken check is a failure
                ok, msg = False, f"check raised {type(exc).__name__}: {exc}"
            self.results.append((inv.name, ok, msg, inv.fatal))
            if not ok:
                ok_all = False
            if verbose:
                tag = "PASS" if ok else ("FAIL" if inv.fatal else "WARN")
                print(f"  [{tag}] {inv.name:<34s} {msg}")
        fatal_fail = any((not ok) and fatal for _n, ok, _m, fatal in self.results)
        if fatal_fail:
            raise SystemExit(f"\nFATAL: {self.stage} failed a required invariant. "
                             "Downstream results cannot be trusted.")
        return ok_all

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame([{"stage": self.stage, "invariant": n, "passed": ok,
                              "message": m, "fatal": f}
                             for n, ok, m, f in self.results])


def close_to(a: float, b: float, tol_percent: float = 1.0) -> Tuple[bool, str]:
    """Helper for cross-stage invariants."""
    if not (np.isfinite(a) and np.isfinite(b)) or b == 0:
        return False, f"non-comparable: {a} vs {b}"
    dev = 100.0 * (a - b) / b
    return abs(dev) <= tol_percent, f"{a:.6g} vs {b:.6g}  ({dev:+.3f}%)"


# Reference values established by the validated Stage 1 run. Stages that
# recompute these must reproduce them; a mismatch means a definition drifted.
REFERENCE: Dict[str, Dict[float, float]] = {
    "Gamma_raw": {0.56: 4.5269, 1.13: 4.3499, 2.32: 3.9056,
                  6.26: 3.1871, 12.25: 3.2014, 17.89: 3.4325},
    "jsq": {0.56: 6.0524, 1.13: 6.0668, 2.32: 6.0663,
            6.26: 6.0494, 12.25: 6.0122, 17.89: 6.0046},
    "D_str": {0.56: 0.28211, 1.13: 0.26178, 2.32: 0.23737,
              6.26: 0.12777, 12.25: 0.05255, 17.89: 0.029392},
    "f_eff": {0.56: 0.061486, 1.13: 0.059471, 2.32: 0.060149,
              6.26: 0.039743, 12.25: 0.016325, 17.89: 0.0085459},
    "C1_over_C0": {0.56: -0.7218, 1.13: -0.7274, 2.32: -0.7380,
                   6.26: -0.7708, 12.25: -0.8297, 17.89: -0.8644},
}


# =============================================================================
# PART 11 — SELF-TEST
# =============================================================================

def _self_test() -> int:
    print("=" * 78)
    print(f"definitions.py v{__version__} — self-test")
    print("=" * 78)
    print(f"SciPy KD-tree: {HAVE_SCIPY}   assignment: {HAVE_SCIPY_OPT}")
    fails = 0

    def check(name, cond, detail=""):
        nonlocal fails
        print(f"  [{'PASS' if cond else 'FAIL'}] {name:<44s} {detail}")
        if not cond:
            fails += 1

    # --- MIC ---------------------------------------------------------------
    box = 10.0
    d = mic(np.array([9.0, -9.0, 0.5]), box)
    check("MIC wraps into [-L/2, L/2]", np.allclose(d, [-1.0, 1.0, 0.5]), str(d))

    # --- blocks ------------------------------------------------------------
    check("block_frames(1000 ps) == 200000", block_frames(1000.0) == 200000)
    check("partial block discarded", n_complete_blocks(2029584) == 10,
          f"2029584 frames -> {n_complete_blocks(2029584)} blocks (script 20 used 10)")
    check("2koh partial block discarded", n_complete_blocks(1452178) == 7)
    try:
        require_whole_frames(52.0, "test lag")
        check("non-integral time rejected", False)
    except SystemExit:
        check("non-integral time rejected", True, "52 fs on a 5 fs grid")

    # --- fit window --------------------------------------------------------
    ok, _ = validate_fit_window(10, 30, lags_ps=[1, 2, 5, 10, 20, 50, 100],
                                raise_on_fail=False)
    check("the phantom 10-30 ps window is rejected", not ok,
          "only 2 lag points on the old grid")
    ok, msgs = validate_fit_window(*FIT_WINDOW, raise_on_fail=False)
    check("adopted 10-100 ps window accepted", ok and not msgs)
    ok, msgs = validate_fit_window(*FIT_WINDOW_ALT, raise_on_fail=False)
    check("100-500 ps window warns on block fraction", ok and len(msgs) == 1)

    # --- jump vectors ------------------------------------------------------
    prev = np.array([[0.0, 0.0, 0.0], [2.45, 0.0, 0.0]])
    cur = np.array([[0.03, 0.0, 0.0], [2.46, 0.0, 0.0]])
    jv = jump_vectors(prev, cur, 0, 1, box=20.0)
    check("dstr uses both oxygens at t+dt", np.allclose(jv.dstr, [2.43, 0, 0]), str(jv.dstr))
    check("dveh is the old carrier's step", np.allclose(jv.dveh, [0.03, 0, 0]))
    check("dtot == dveh + dstr", np.allclose(jv.dtot, jv.dveh + jv.dstr))
    check("dtot == r_B(t+dt) - r_A(t)",
          np.allclose(jv.dtot, mic(cur[1] - prev[0], 20.0)))
    check("dpre is the pre-event separation", np.allclose(jv.dpre, [2.45, 0, 0]))
    check("both cone axes available",
          np.allclose(cone_axis(jv, "post"), jv.u_post)
          and np.allclose(cone_axis(jv, "pre"), jv.u_pre))
    check("pre/post axes nearly parallel", jv.cos_pre_post > 0.999,
          f"cos = {jv.cos_pre_post:.6f}")

    # --- identity ----------------------------------------------------------
    rng = np.random.default_rng(0)
    Opos = rng.random((10, 3)) * 12.0
    Hpos = []
    for i in range(10):
        nh = 1 if i < 3 else 2
        for k in range(nh):
            Hpos.append(Opos[i] + np.array([0.98 * (1 if k == 0 else -1), 0.0, 0.0]))
    Hpos = np.asarray(Hpos)
    mask, h2o, counts, fb = assign_hydroxide(Opos, Hpos, 12.0, n_oh=3)
    check("identity finds the right number", int(mask.sum()) == 3 and not fb,
          f"n_OH={int(mask.sum())}, fallback={fb}")

    # --- pairing -----------------------------------------------------------
    Op = np.array([[0.0, 0, 0], [3.0, 0, 0], [6.0, 0, 0]])
    Oc = Op.copy()
    pairs, mism = pair_events([0, 1], [1, 2], Op, Oc, box=50.0)
    check("pairing returns a permutation", len(pairs) == 2 and not mism, str(pairs))
    pairs, mism = pair_events([0, 1], [2], Op, Oc, box=50.0)
    check("count mismatch reported, not raised", mism and len(pairs) == 1)

    # --- statistics --------------------------------------------------------
    check("sem of a single value is 0", sem([1.0]) == 0.0)
    r, e = ratio_with_error(10.0, 1.0, 2.0, 0.1)
    check("ratio error in quadrature", abs(r - 5.0) < 1e-9 and abs(e - 5.0 * math.hypot(0.1, 0.05)) < 1e-9,
          f"{r:.3f} +/- {e:.3f}")

    # --- MSD + fit ---------------------------------------------------------
    # fit_diffusion on an exactly linear MSD: slope = 2*dim*D by construction.
    lin = pd.DataFrame({"lag_ps": [10, 20, 30, 40, 50, 70, 100]})
    lin["msd_A2"] = 6.0 * 0.25 * lin["lag_ps"]          # D = 0.25 in 3-D
    D, slope, r2, npt = fit_diffusion(lin, fit_min=10, fit_max=100, dim=3)
    check("fit_diffusion recovers D from a linear MSD",
          abs(D - 0.25) < 1e-12 and abs(r2 - 1.0) < 1e-12, f"D={D:.6f}, R2={r2:.6f}")
    check("exponent of a linear MSD is 1",
          abs(diffusive_exponent(lin, 10, 100) - 1.0) < 1e-9)

    # msd_from_positions on ballistic motion x = v t: MSD(tau) = v^2 tau^2 exactly,
    # so the log-log exponent must be 2. This tests the time-origin averaging
    # rather than the fit.
    n = 4001
    dt = 0.005
    pos = np.zeros((n, 1, 3))
    pos[:, 0, 0] = 2.0 * np.arange(n) * dt              # v = 2 A/ps
    msd = msd_from_positions(pos, dt_ps=dt, lags_ps=[1, 2, 5, 10])
    exact = np.allclose(msd["msd_A2"].values,
                        (2.0 * msd["lag_ps"].values) ** 2, rtol=1e-12)
    check("msd_from_positions exact for ballistic motion", exact,
          f"exponent = {diffusive_exponent(msd, 1, 10):.6f} (expect 2)")
    check("ballistic exponent == 2", abs(diffusive_exponent(msd, 1, 10) - 2.0) < 1e-9)

    # --- invariants --------------------------------------------------------
    inv = InvariantSet("self-test")
    inv.add("trivially true", "", lambda: (True, "ok"))
    inv.add("non-fatal failure warns", "", lambda: (False, "expected"), fatal=False)
    passed = inv.run(verbose=False)
    check("InvariantSet reports failure without raising", passed is False)

    # --- parameters, variants, provenance ----------------------------------
    pc = Params()
    check("default Params is canonical", pc.is_canonical() and pc.variant_tag() == "canonical",
          pc.variant_tag())
    p2 = Params(local_shell_cut=5.0, commitment_ps=0.5)
    check("variant tag records what changed", p2.variant_tag() == "tc0.5_shell5",
          p2.variant_tag())
    check("canonical and variant tags differ",
          stage_outdir(Path("/t"), pc) != stage_outdir(Path("/t"), p2),
          f"{stage_outdir(Path('/t'), pc)}  vs  {stage_outdir(Path('/t'), p2)}")
    pseq_a = Params(tau_core_fs=(0.0, 50.0, 150.0))
    pseq_b = Params(tau_core_fs=(0.0, 25.0, 200.0))
    check("different sequence values produce different tags",
          pseq_a.variant_tag() != pseq_b.variant_tag(),
          f"{pseq_a.variant_tag()}  vs  {pseq_b.variant_tag()}")
    check("parameter digest distinguishes sequence sweeps",
          pseq_a.parameter_digest() != pseq_b.parameter_digest())

    ok_g, why_g = reference_applies("Gamma_raw", p2)
    check("shell/tc sweep does not disable the Gamma check", ok_g, why_g)
    p3 = Params(fit_min_ps=20.0)
    ok_d, why_d = reference_applies("D_str", p3)
    ok_gam, _ = reference_applies("Gamma_raw", p3)
    check("fit-window sweep disables D_str check but not Gamma",
          (not ok_d) and ok_gam, why_d)

    import tempfile, json as _json
    with tempfile.TemporaryDirectory() as td:
        pp = write_provenance(Path(td), "self-test", p2)
        rec = _json.loads(pp.read_text())
        check("provenance records non-default parameters",
              rec["variant_tag"] == "tc0.5_shell5" and not rec["canonical"]
              and set(rec["non_default"]) == {"local_shell_cut", "commitment_ps"},
              str(sorted(rec["non_default"])))
        check("provenance records source and parameter hashes",
              len(rec.get("definitions_sha256", "")) == 64
              and len(rec.get("parameter_sha256", "")) == 64
              and rec.get("runtime", {}).get("python_executable") == sys.executable)

    try:
        Params(commitment_ps=0.0007).validate()
        check("Params.validate rejects a non-integral time", False)
    except SystemExit:
        check("Params.validate rejects a non-integral time", True, "0.7 fs on a 5 fs grid")

    # --- reference table ---------------------------------------------------
    check("reference values cover all six systems",
          all(len(v) == 6 for v in REFERENCE.values()),
          f"{list(REFERENCE)}")

    print("=" * 78)
    print(f"{'ALL CHECKS PASSED' if fails == 0 else f'{fails} CHECK(S) FAILED'}")
    print("=" * 78)
    return 1 if fails else 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--show-conventions", action="store_true")
    ap.add_argument("--show-params", action="store_true",
                    help="Resolve the parameter set, print its variant tag and "
                         "output path, and validate it. Use this to dry-run a "
                         "sweep before submitting it.")
    Params.add_arguments(ap)
    a = ap.parse_args()

    if a.show_params:
        prm = Params.from_args(a)
        print(f"definitions.py v{__version__}")
        print(f"  variant tag   : {prm.variant_tag()}")
        print(f"  canonical     : {prm.is_canonical()}")
        nd = prm.non_default()
        if nd:
            print("  non-default   :")
            for k in sorted(nd):
                print(f"      {k:<20s} {getattr(Params(), k)}  ->  {nd[k]}")
            print("  reference checks under these parameters:")
            for q in sorted(REFERENCE):
                ok, why = reference_applies(q, prm)
                print(f"      {q:<14s} {'ENFORCED' if ok else 'skipped '}  {why}")
        else:
            print("  all reference checks ENFORCED")
        print(f"  output subdir : <base>/{prm.variant_tag()}/")
        sys.exit(0)
    if a.show_conventions:
        print(f"definitions.py v{__version__}")
        print(f"  saved dt          {SAVED_DT_FS} fs")
        print(f"  block             {BLOCK_PS} ps = {block_frames()} frames (partial discarded)")
        print(f"  fit window        {FIT_WINDOW[0]}-{FIT_WINDOW[1]} ps  (alt {FIT_WINDOW_ALT})")
        print(f"  lag grid          {LAGS_PS}")
        print(f"  identity switch   r0={OH_SWITCH_R0} A, a={OH_SWITCH_A} A")
        print(f"  H-bond            O-O < {HB_OO_CUT} A, angle > {HB_ANGLE_CUT} deg")
        print(f"  contacts          K {K_CONTACT_CUT} A, OH-OH {OHOH_CONTACT_CUT} A")
        print(f"  local shell       {LOCAL_SHELL_CUT} A")
        print(f"  cone              {CONE_CUT} A, half-angle {CONE_HALF_ANGLE} deg, "
              f"conventions {CONE_CONVENTIONS}")
        print(f"  cage              {CAGE_CUT} A")
        print(f"  commitment        {COMMITMENT_PS} ps")
        sys.exit(0)
    sys.exit(_self_test() if a.self_test else _self_test())
