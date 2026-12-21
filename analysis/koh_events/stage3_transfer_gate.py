#!/usr/bin/env python3
"""
stage3_transfer_gate.py — STAGE 3: pre-transfer solvation gate.

This stage asks which local states make a raw hydroxide identity exchange likely
and which states determine whether that exchange is a backhop, a committed
single transfer, or a forward/multihop event.

The calculator performs one streaming trajectory pass per system and writes:

    stage3_population_blocks.csv   population baselines vs shell cutoff
    stage3_event_blocks.csv        raw rates and fate probabilities vs commitment
    stage3_by_fate_blocks.csv      pre-event descriptors by fate and cutoff
    stage3_gate_blocks.csv         within-concentration binary gate statistics
    stage3_diagnostics.csv         identity, event, aliasing and fingerprint checks
    stage3_events.csv.gz           optional shared event catalogue for Stages 3–5

Scientific conventions
----------------------
* Identity, pairing, MIC, H-bond criteria, blocks and provenance come only from
  definitions.py.
* Walker labels are continuous over the full trajectory and never reset at a
  block boundary.
* A transfer A -> B is detected between saved frames t-1 and t. Descriptors are
  evaluated at t-1, where A is hydroxide and B is the donating water.
* Fate at commitment time tc is walker resolved:
      backhop : the same walker is on A
      single  : the same walker remains on B
      forward : the same walker is on neither A nor B
* Population and event statistics use complete 1 ns blocks. Commitment is
  evaluated with the full trajectory, including the terminal partial block.
* The event catalogue is written incrementally; the complete event table is
  never held in memory.

The primary commitment time is the Stage-0 value (1 ps). The canonical
sensitivity grid is 0.2, 0.5, 1.0 and 2.0 ps. The canonical local-composition
shell is 4.5 A, while the cutoff scan is 3.3, 3.8, 4.3, 4.5, 4.8, 5.3, 5.8 A.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import definitions as D  # noqa: E402

STAGE = "stage3_transfer_gate"
STAGE_VERSION = "1.0.0-candidate"
SOURCE_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
FATES = ("backhop", "single", "forward")
ALL_FATES = FATES + ("both", "end")
DEFAULT_COMMITMENT_TIMES_PS = (0.2, 0.5, 1.0, 2.0)
DEFAULT_R_CUTS_A = (3.3, 3.8, 4.3, 4.5, 4.8, 5.3, 5.8)
DEFAULT_LOW_COORD_MAX = 3
DEFAULT_HIST_MAX = 8
GATES = ("low_coord", "K_capped", "OH_crowded", "ion_contact")


# =============================================================================
# Stage-specific configuration and collision-safe output tags
# =============================================================================


def _clean_float(x: float) -> str:
    text = f"{float(x):g}"
    return text.replace("-", "m").replace(".", "p")


def _sequence_token(name: str, values: Sequence[float]) -> str:
    vals = tuple(float(x) for x in values)
    encoded = "-".join(_clean_float(x) for x in vals)
    if len(vals) <= 8 and len(encoded) <= 64:
        return f"{name}{encoded}"
    payload = json.dumps(vals, separators=(",", ":"))
    digest = hashlib.sha256(payload.encode()).hexdigest()[:12]
    return f"{name}{len(vals)}-{digest}"


@dataclass(frozen=True)
class Stage3Config:
    commitment_times_ps: Tuple[float, ...] = DEFAULT_COMMITMENT_TIMES_PS
    r_cuts_A: Tuple[float, ...] = DEFAULT_R_CUTS_A
    low_coord_max: int = DEFAULT_LOW_COORD_MAX
    hist_max: int = DEFAULT_HIST_MAX

    def validate(self, prm: D.Params) -> None:
        if not self.commitment_times_ps:
            raise ValueError("At least one commitment time is required.")
        if any(x <= 0 for x in self.commitment_times_ps):
            raise ValueError("Commitment times must be positive.")
        if tuple(sorted(set(self.commitment_times_ps))) != self.commitment_times_ps:
            raise ValueError("Commitment times must be unique and increasing.")
        for tc in self.commitment_times_ps:
            D.require_whole_frames(tc * 1000.0, f"commitment {tc:g} ps",
                                   prm.saved_dt_fs)
        if not any(np.isclose(self.commitment_times_ps, prm.commitment_ps)):
            raise ValueError(
                f"Primary commitment time {prm.commitment_ps:g} ps must appear "
                "in --commitment-times-ps.")
        if not self.r_cuts_A:
            raise ValueError("At least one local-shell cutoff is required.")
        if any(x <= 0 for x in self.r_cuts_A):
            raise ValueError("Local-shell cutoffs must be positive.")
        if tuple(sorted(set(self.r_cuts_A))) != self.r_cuts_A:
            raise ValueError("Local-shell cutoffs must be unique and increasing.")
        if not any(np.isclose(self.r_cuts_A, prm.local_shell_cut)):
            raise ValueError(
                f"Canonical shell {prm.local_shell_cut:g} A must appear in "
                "--r-cuts-A.")
        if self.low_coord_max < 0:
            raise ValueError("--low-coord-max must be non-negative.")
        if self.hist_max < self.low_coord_max:
            raise ValueError("--hist-max must be >= --low-coord-max.")

    def to_dict(self) -> Dict[str, object]:
        return {
            "commitment_times_ps": list(self.commitment_times_ps),
            "r_cuts_A": list(self.r_cuts_A),
            "low_coord_max": int(self.low_coord_max),
            "hist_max": int(self.hist_max),
        }

    def digest(self) -> str:
        payload = json.dumps(self.to_dict(), sort_keys=True,
                             separators=(",", ":"), allow_nan=False)
        return hashlib.sha256(payload.encode()).hexdigest()

    def is_canonical(self) -> bool:
        return self == Stage3Config()

    def variant_tag(self, prm: D.Params) -> str:
        bits: List[str] = []
        if not prm.is_canonical():
            bits.append(prm.variant_tag())
        base = Stage3Config()
        if self.commitment_times_ps != base.commitment_times_ps:
            bits.append(_sequence_token("tcs", self.commitment_times_ps))
        if self.r_cuts_A != base.r_cuts_A:
            bits.append(_sequence_token("rcuts", self.r_cuts_A))
        if self.low_coord_max != base.low_coord_max:
            bits.append(f"low{self.low_coord_max}")
        if self.hist_max != base.hist_max:
            bits.append(f"hist{self.hist_max}")
        return "canonical" if not bits else "_".join(bits)


# =============================================================================
# Running block accumulators
# =============================================================================


@dataclass
class RunningMeans:
    n_rows: int = 0
    sums: Dict[str, float] = field(default_factory=lambda: defaultdict(float))
    counts: Dict[str, int] = field(default_factory=lambda: defaultdict(int))

    def add(self, values: Dict[str, object]) -> None:
        self.n_rows += 1
        for key, value in values.items():
            try:
                x = float(value)
            except (TypeError, ValueError):
                continue
            if np.isfinite(x):
                self.sums[key] += x
                self.counts[key] += 1

    def means(self, prefix: str = "") -> Dict[str, object]:
        out: Dict[str, object] = {}
        for key in sorted(self.sums):
            n = self.counts[key]
            out[f"{prefix}{key}"] = self.sums[key] / n if n else np.nan
        return out


@dataclass
class FateCounter:
    n_total: int = 0
    counts: Dict[str, int] = field(default_factory=lambda: defaultdict(int))

    def add(self, fate: str) -> None:
        self.n_total += 1
        self.counts[str(fate)] += 1

    def record(self) -> Dict[str, object]:
        out: Dict[str, object] = {"n_events": int(self.n_total)}
        for fate in ALL_FATES:
            n = int(self.counts.get(fate, 0))
            out[f"N_{fate}"] = n
            out[f"P_{fate}"] = n / self.n_total if self.n_total else np.nan
        n_cls = sum(int(self.counts.get(f, 0)) for f in FATES)
        out["n_classifiable"] = n_cls
        for fate in FATES:
            n = int(self.counts.get(fate, 0))
            out[f"P_{fate}_classifiable"] = n / n_cls if n_cls else np.nan
        return out


# =============================================================================
# Geometry and local descriptors
# =============================================================================


def owner_hydrogens(h_to_o: np.ndarray) -> Dict[int, np.ndarray]:
    tmp: Dict[int, List[int]] = defaultdict(list)
    for h, owner in enumerate(np.asarray(h_to_o, dtype=int)):
        tmp[int(owner)].append(int(h))
    return {o: np.asarray(v, dtype=np.int64) for o, v in tmp.items()}


def angle_OHO(Od: np.ndarray, H: np.ndarray, Oa: np.ndarray,
              box: float) -> float:
    v1 = D.mic(Od - H, box)
    v2 = D.mic(Oa - H, box)
    n1 = float(np.linalg.norm(v1))
    n2 = float(np.linalg.norm(v2))
    if n1 < 1e-12 or n2 < 1e-12:
        return np.nan
    c = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
    return float(np.degrees(np.arccos(c)))


def transfer_geometry(A: int, B: int,
                      prev_O: np.ndarray, prev_H: np.ndarray,
                      prev_h_to_o: np.ndarray,
                      cur_h_to_o: np.ndarray,
                      box: float, prm: D.Params) -> Dict[str, object]:
    """Geometry of the B-H...A proton-donation bond on the pre-event frame."""
    hB = np.where(prev_h_to_o == int(B))[0]
    moved = np.where(
        (prev_h_to_o == int(B)) & (cur_h_to_o == int(A))
    )[0]
    candidates = moved if len(moved) else hB

    dAB = float(np.linalg.norm(D.mic(prev_O[A] - prev_O[B], box)))
    best_angle = np.nan
    best_h = -1
    if len(candidates):
        angles = np.asarray([
            angle_OHO(prev_O[B], prev_H[h], prev_O[A], box)
            for h in candidates
        ], dtype=float)
        if np.isfinite(angles).any():
            idx = int(np.nanargmax(angles))
            best_angle = float(angles[idx])
            best_h = int(candidates[idx])

    return {
        "d_AB_pre_A": dAB,
        "B_to_A_angle_deg_pre": best_angle,
        "B_to_A_is_hbond_pre": int(
            dAB < prm.hb_oo_cut
            and np.isfinite(best_angle)
            and best_angle > prm.hb_angle_cut
        ),
        "transfer_H_index": int(moved[0]) if len(moved) == 1 else best_h,
        "n_transferred_H": int(len(moved)),
        "transfer_H_unique": int(len(moved) == 1),
    }


def acceptor_counts_for_sites(Opos: np.ndarray, Hpos: np.ndarray,
                              h_to_o: np.ndarray, counts: np.ndarray,
                              sites: Iterable[int], box: float,
                              prm: D.Params) -> Dict[int, int]:
    return {
        int(site): D.hbond_mask(
            Opos, Hpos, h_to_o, counts, int(site), box,
            prm.hb_oo_cut, prm.hb_angle_cut
        )
        for site in sites
    }


def contact_gates(central: int, Opos: np.ndarray, Kpos: np.ndarray,
                  oh_mask: np.ndarray, box: float,
                  prm: D.Params) -> Dict[str, int]:
    if len(Kpos):
        dK = np.linalg.norm(D.mic(Kpos - Opos[central], box), axis=1)
        chi_k = int(np.any(dK < prm.k_contact_cut))
    else:
        chi_k = 0

    other_oh = np.where(oh_mask)[0]
    other_oh = other_oh[other_oh != int(central)]
    if len(other_oh):
        dOH = np.linalg.norm(
            D.mic(Opos[other_oh] - Opos[central], box), axis=1
        )
        chi_oh = int(np.any(dOH < prm.ohoh_contact_cut))
    else:
        chi_oh = 0

    return {
        "K_capped": chi_k,
        "OH_crowded": chi_oh,
        "ion_contact": int(chi_k or chi_oh),
    }


def local_shell_descriptors(central: int, Opos: np.ndarray, Kpos: np.ndarray,
                            oh_mask: np.ndarray, box: float,
                            r_cuts: Sequence[float]) -> Dict[float, Dict[str, float]]:
    dO = np.linalg.norm(D.mic(Opos - Opos[central], box), axis=1)
    if len(Kpos):
        dK = np.linalg.norm(D.mic(Kpos - Opos[central], box), axis=1)
    else:
        dK = np.empty(0, dtype=float)

    is_self = np.arange(len(Opos)) == int(central)
    is_oh = np.asarray(oh_mask, dtype=bool) & (~is_self)
    is_wat = (~np.asarray(oh_mask, dtype=bool)) & (~is_self)

    out: Dict[float, Dict[str, float]] = {}
    for r in r_cuts:
        rr = float(r)
        n_wat = int(np.sum(is_wat & (dO < rr)))
        n_oh = int(np.sum(is_oh & (dO < rr)))
        n_cat = int(np.sum(dK < rr))
        total = n_wat + n_oh + n_cat
        out[rr] = {
            "n_watO": float(n_wat),
            "n_cat": float(n_cat),
            "n_OH": float(n_oh),
            "f_wat": n_wat / total if total else np.nan,
            "f_cat": n_cat / total if total else np.nan,
            "f_OH": n_oh / total if total else np.nan,
            "n_ion": float(n_cat + n_oh),
            "f_ion": (n_cat + n_oh) / total if total else np.nan,
        }
    return out


# =============================================================================
# Event catalogue
# =============================================================================


BASE_EVENT_COLUMNS = [
    "event_id", "system", "c_M", "frame", "pre_frame", "block", "pre_block",
    "crosses_block_boundary", "complete_block", "time_ps", "walker",
    "A_old_O", "B_new_O", "pair_distance_A", "jump_pre_A", "jump_post_A",
    "axis_cos_pre_post", "pre_nacc", "pre_low_coord", "pre_K_capped",
    "pre_OH_crowded", "pre_ion_contact", "pre_n_watO_canonical",
    "pre_n_cat_canonical", "pre_n_OH_canonical", "pre_f_wat_canonical", "pre_f_ion_canonical",
    "d_AB_pre_A", "B_to_A_angle_deg_pre", "B_to_A_is_hbond_pre",
    "transfer_H_index", "n_transferred_H", "transfer_H_unique",
]


def commitment_suffix(tc: float) -> str:
    return _clean_float(tc)


class EventWriter:
    def __init__(self, path: Path, enabled: bool,
                 commitment_times_ps: Sequence[float]):
        self.path = Path(path)
        self.enabled = bool(enabled)
        self.handle = None
        self.writer = None
        suffixes = [commitment_suffix(tc) for tc in commitment_times_ps]
        self.columns = list(BASE_EVENT_COLUMNS)
        self.columns += [f"fate_tc{x}" for x in suffixes]
        self.columns += [f"set_fate_tc{x}" for x in suffixes]
        self.columns += [f"set_walker_disagree_tc{x}" for x in suffixes]
        if self.enabled:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.handle = gzip.open(self.path, "wt", newline="", compresslevel=6)
            self.writer = csv.DictWriter(
                self.handle, fieldnames=self.columns, extrasaction="ignore"
            )
            self.writer.writeheader()

    def write(self, row: Dict[str, object]) -> None:
        if self.writer is not None:
            self.writer.writerow({k: row.get(k, "") for k in self.columns})

    def close(self) -> None:
        if self.handle is not None:
            self.handle.close()
            self.handle = None


# =============================================================================
# Per-system analysis
# =============================================================================


def analyse_system(system: str, root: Path, traj_name: str,
                   prm: D.Params, cfg: Stage3Config,
                   outdir: Path, max_frames: Optional[int], progress: int,
                   write_events: bool) -> Dict[str, pd.DataFrame]:
    meta = D.system_meta(system)
    box = float(meta["box"])
    n_oh = int(meta["n_OH"])
    c_M = float(meta["c_M"])
    n_atoms = int(meta["n_atoms"])
    xyz = root / system / traj_name
    if not xyz.exists():
        raise FileNotFoundError(xyz)

    bframes = D.block_frames(prm.block_ps, prm.saved_dt_fs)
    target_frames = int(meta["n_frames_hint"])
    if max_frames is not None:
        target_frames = min(target_frames, int(max_frames))
    expected_n_blocks = D.n_complete_blocks(
        target_frames, prm.block_ps, prm.saved_dt_fs
    )

    commit_frames = {
        float(tc): D.require_whole_frames(
            float(tc) * 1000.0, f"commitment {tc:g} ps", prm.saved_dt_fs
        )
        for tc in cfg.commitment_times_ps
    }
    primary_tc = float(prm.commitment_ps)
    canonical_r = float(prm.local_shell_cut)

    print("\n" + "=" * 100)
    print(f"STAGE 3 | {system}: c={c_M:g} M, N_OH={n_oh}, box={box:.4f} A")
    print(f"  trajectory       : {xyz}")
    print(f"  commitment / ps  : {list(cfg.commitment_times_ps)}; primary={primary_tc:g}")
    print(f"  local shells / A : {list(cfg.r_cuts_A)}; canonical={canonical_r:g}")
    print(f"  population stride: {prm.population_stride} frames "
          f"({prm.population_stride * prm.saved_dt_fs:g} fs)")
    print(f"  event catalogue  : {'ON' if write_events else 'OFF'}")
    print("=" * 100, flush=True)

    population: Dict[Tuple[int, float], RunningMeans] = defaultdict(RunningMeans)
    population_hist: Dict[Tuple[int, int], RunningMeans] = defaultdict(RunningMeans)
    event_overall: Dict[Tuple[int, float], RunningMeans] = defaultdict(RunningMeans)
    fate_counts: Dict[Tuple[int, float], FateCounter] = defaultdict(FateCounter)
    by_fate: Dict[Tuple[int, float, str, float], RunningMeans] = defaultdict(RunningMeans)
    gate_counts: Dict[Tuple[int, float, str, int], FateCounter] = defaultdict(FateCounter)

    O_idx = H_idx = K_idx = None
    prev: Optional[Dict[str, object]] = None
    walker_site: Dict[int, int] = {}
    site_walker: Dict[int, int] = {}

    store: Dict[int, Dict[str, object]] = {}
    pending: Dict[int, List[Tuple[int, float]]] = defaultdict(list)

    n_frames = 0
    fallback = 0
    mismatch = 0
    unknown_walker = 0
    n_events = 0
    n_complete_events = 0
    n_cross_boundary = 0
    n_transfer_h_nonunique = 0
    n_event_catalogued = 0

    fingerprint_all = hashlib.sha256()
    fingerprint_complete = hashlib.sha256()

    event_path = outdir / "stage3_events.csv.gz"
    writer = EventWriter(event_path, write_events, cfg.commitment_times_ps)

    def aggregate_resolved(rec: Dict[str, object], tc: float,
                           fate: str, set_fate: str) -> None:
        block = int(rec["block"])
        key = (block, float(tc))
        fate_counts[key].add(fate)

        alias = float(set_fate != fate) if fate in FATES and set_fate in FATES else np.nan
        canonical = rec["local_by_cut"][canonical_r]
        common = {
            "pre_nacc": rec["pre_nacc"],
            "pre_low_coord": rec["pre_low_coord"],
            "pre_K_capped": rec["pre_K_capped"],
            "pre_OH_crowded": rec["pre_OH_crowded"],
            "pre_ion_contact": rec["pre_ion_contact"],
            "d_AB_pre_A": rec["d_AB_pre_A"],
            "B_to_A_angle_deg_pre": rec["B_to_A_angle_deg_pre"],
            "B_to_A_is_hbond_pre": rec["B_to_A_is_hbond_pre"],
            "transfer_H_unique": rec["transfer_H_unique"],
            "axis_cos_pre_post": rec["axis_cos_pre_post"],
            "set_walker_disagree": alias,
            **canonical,
        }
        event_overall[key].add(common)

        for rcut, local in rec["local_by_cut"].items():
            vals = {
                "pre_nacc": rec["pre_nacc"],
                "pre_low_coord": rec["pre_low_coord"],
                "pre_K_capped": rec["pre_K_capped"],
                "pre_OH_crowded": rec["pre_OH_crowded"],
                "pre_ion_contact": rec["pre_ion_contact"],
                "d_AB_pre_A": rec["d_AB_pre_A"],
                "B_to_A_angle_deg_pre": rec["B_to_A_angle_deg_pre"],
                "B_to_A_is_hbond_pre": rec["B_to_A_is_hbond_pre"],
                "transfer_H_unique": rec["transfer_H_unique"],
                "axis_cos_pre_post": rec["axis_cos_pre_post"],
                "set_walker_disagree": alias,
                **local,
            }
            by_fate[(block, float(tc), fate, float(rcut))].add(vals)

        gates = {
            "low_coord": int(rec["pre_low_coord"]),
            "K_capped": int(rec["pre_K_capped"]),
            "OH_crowded": int(rec["pre_OH_crowded"]),
            "ion_contact": int(rec["pre_ion_contact"]),
        }
        for name, state in gates.items():
            gate_counts[(block, float(tc), name, int(state))].add(fate)

    def finalize_event_if_ready(eid: int) -> None:
        nonlocal n_event_catalogued
        rec = store.get(eid)
        if rec is None:
            return
        if len(rec["fates"]) != len(cfg.commitment_times_ps):
            return
        out = {k: v for k, v in rec.items() if k not in {"local_by_cut", "fates", "set_fates"}}
        for tc in cfg.commitment_times_ps:
            suffix = commitment_suffix(tc)
            f = rec["fates"].get(float(tc), "end")
            sf = rec["set_fates"].get(float(tc), "end")
            out[f"fate_tc{suffix}"] = f
            out[f"set_fate_tc{suffix}"] = sf
            out[f"set_walker_disagree_tc{suffix}"] = (
                float(f != sf) if f in FATES and sf in FATES else np.nan
            )
        writer.write(out)
        n_event_catalogued += 1
        del store[eid]

    try:
        for frame, symbols, coords in D.iter_xyz(
                xyz, n_atoms, True, max_frames):
            if O_idx is None:
                O_idx, H_idx, K_idx = D.species_indices(symbols)
            Opos = coords[O_idx]
            Hpos = coords[H_idx]
            Kpos = coords[K_idx] if len(K_idx) else np.zeros((0, 3))

            oh_mask, h_to_o, counts, fb = D.assign_hydroxide(
                Opos, Hpos, box, n_oh, prm.oh_switch_r0, prm.oh_switch_a
            )
            if fb:
                fallback += 1

            cur = {
                "Opos": Opos,
                "Hpos": Hpos,
                "Kpos": Kpos,
                "oh_mask": oh_mask,
                "h_to_o": h_to_o,
                "counts": counts,
            }

            if not walker_site:
                sites = np.sort(np.where(oh_mask)[0])
                walker_site = {int(w): int(s) for w, s in enumerate(sites)}
                site_walker = {int(s): int(w) for w, s in walker_site.items()}

            # Population controls: complete blocks only; each hydroxide is one
            # observation, so systems with many defects do not receive an
            # artificial concentration-dependent per-frame weight after block
            # averaging.
            block = int(frame // bframes)
            if frame % prm.population_stride == 0 and block < expected_n_blocks:
                sites = np.where(oh_mask)[0]
                nacc = acceptor_counts_for_sites(
                    Opos, Hpos, h_to_o, counts, sites, box, prm
                )
                for central in sites:
                    central = int(central)
                    na = int(nacc[central])
                    gates = contact_gates(
                        central, Opos, Kpos, oh_mask, box, prm
                    )
                    local = local_shell_descriptors(
                        central, Opos, Kpos, oh_mask, box, cfg.r_cuts_A
                    )
                    for rcut, desc in local.items():
                        population[(block, float(rcut))].add({
                            "nacc": na,
                            "low_coord": int(na <= cfg.low_coord_max),
                            **gates,
                            **desc,
                        })
                    hbin = min(na, cfg.hist_max)
                    population_hist[(block, int(hbin))].add({"probability": 1.0})

            # Detect identity exchanges and calculate descriptors on prev frame.
            if prev is not None and not np.array_equal(prev["oh_mask"], oh_mask):
                removed = np.where(prev["oh_mask"] & (~oh_mask))[0]
                added = np.where(oh_mask & (~prev["oh_mask"]))[0]
                pairs, mism = D.pair_events(
                    removed, added, prev["Opos"], Opos, box
                )
                if mism:
                    mismatch += 1

                old_sites = [int(A) for A, _B, _d in pairs]
                nacc_old = acceptor_counts_for_sites(
                    prev["Opos"], prev["Hpos"], prev["h_to_o"],
                    prev["counts"], old_sites, box, prm
                )

                updates: List[Tuple[int, int, int]] = []
                for A, B, pair_distance in pairs:
                    A, B = int(A), int(B)
                    w = site_walker.get(A)
                    if w is None:
                        unknown_walker += 1
                        continue
                    w = int(w)

                    jv = D.jump_vectors(prev["Opos"], Opos, A, B, box)
                    geometry = transfer_geometry(
                        A, B, prev["Opos"], prev["Hpos"],
                        prev["h_to_o"], h_to_o, box, prm
                    )
                    if not geometry["transfer_H_unique"]:
                        n_transfer_h_nonunique += 1
                    gates = contact_gates(
                        A, prev["Opos"], prev["Kpos"],
                        prev["oh_mask"], box, prm
                    )
                    local = local_shell_descriptors(
                        A, prev["Opos"], prev["Kpos"],
                        prev["oh_mask"], box, cfg.r_cuts_A
                    )
                    pre_nacc = int(nacc_old[A])
                    event_block = int(frame // bframes)
                    pre_block = int((frame - 1) // bframes)
                    complete = int(event_block < expected_n_blocks)
                    crosses = int(event_block != pre_block)
                    if complete:
                        n_complete_events += 1
                    if crosses:
                        n_cross_boundary += 1

                    rec: Dict[str, object] = {
                        "event_id": int(n_events),
                        "system": system,
                        "c_M": c_M,
                        "frame": int(frame),
                        "pre_frame": int(frame - 1),
                        "block": event_block,
                        "pre_block": pre_block,
                        "crosses_block_boundary": crosses,
                        "complete_block": complete,
                        "time_ps": frame * prm.saved_dt_fs / 1000.0,
                        "walker": w,
                        "A_old_O": A,
                        "B_new_O": B,
                        "pair_distance_A": float(pair_distance),
                        "jump_pre_A": float(jv.len_pre),
                        "jump_post_A": float(jv.len_str),
                        "axis_cos_pre_post": float(jv.cos_pre_post),
                        "pre_nacc": pre_nacc,
                        "pre_low_coord": int(pre_nacc <= cfg.low_coord_max),
                        "pre_K_capped": int(gates["K_capped"]),
                        "pre_OH_crowded": int(gates["OH_crowded"]),
                        "pre_ion_contact": int(gates["ion_contact"]),
                        "local_by_cut": local,
                        "fates": {},
                        "set_fates": {},
                        **geometry,
                    }
                    cdesc = local[canonical_r]
                    rec.update({
                        "pre_n_watO_canonical": cdesc["n_watO"],
                        "pre_n_cat_canonical": cdesc["n_cat"],
                        "pre_n_OH_canonical": cdesc["n_OH"],
                        "pre_f_wat_canonical": cdesc["f_wat"],
                        "pre_f_ion_canonical": cdesc["f_ion"],
                    })

                    eid = int(n_events)
                    store[eid] = rec
                    for tc, ncf in commit_frames.items():
                        pending[int(frame + ncf)].append((eid, float(tc)))

                    fp_line = f"{system},{frame},{w},{A},{B}\n".encode()
                    fingerprint_all.update(fp_line)
                    if complete:
                        fingerprint_complete.update(fp_line)

                    updates.append((w, A, B))
                    n_events += 1

                # Apply simultaneous site updates only after every event on this
                # frame has been described using the same pre-event mapping.
                for w, A, _B in updates:
                    site_walker.pop(A, None)
                for w, _A, B in updates:
                    walker_site[w] = B
                    site_walker[B] = w

            # Resolve all commitment tests scheduled for the current frame.
            if frame in pending:
                for eid, tc in pending.pop(frame):
                    rec = store.get(int(eid))
                    if rec is None:
                        continue
                    A = int(rec["A_old_O"])
                    B = int(rec["B_new_O"])
                    pos = int(walker_site[int(rec["walker"])])
                    fate = (
                        "backhop" if pos == A else
                        "single" if pos == B else
                        "forward"
                    )
                    a_in = bool(oh_mask[A])
                    b_in = bool(oh_mask[B])
                    set_fate = (
                        "backhop" if (a_in and not b_in) else
                        "single" if (b_in and not a_in) else
                        "forward" if (not a_in and not b_in) else
                        "both"
                    )
                    rec["fates"][float(tc)] = fate
                    rec["set_fates"][float(tc)] = set_fate
                    if int(rec["complete_block"]):
                        aggregate_resolved(rec, float(tc), fate, set_fate)
                    finalize_event_if_ready(int(eid))

            prev = cur
            n_frames = int(frame + 1)
            if progress and n_frames % progress == 0:
                print(
                    f"    {system}: {n_frames:,} frames, {n_events:,} events, "
                    f"held={len(store):,}", flush=True
                )

        # Any events too close to the trajectory end receive fate=end at missing
        # commitment times. Complete-block events should never enter this branch
        # for the production trajectories because the partial tail is >2 ps.
        for eid in list(store):
            rec = store[eid]
            for tc in cfg.commitment_times_ps:
                if float(tc) not in rec["fates"]:
                    rec["fates"][float(tc)] = "end"
                    rec["set_fates"][float(tc)] = "end"
                    if int(rec["complete_block"]):
                        aggregate_resolved(rec, float(tc), "end", "end")
            finalize_event_if_ready(eid)
    finally:
        writer.close()

    n_blocks = D.n_complete_blocks(n_frames, prm.block_ps, prm.saved_dt_fs)
    if n_blocks != expected_n_blocks:
        raise RuntimeError(
            f"{system}: expected {expected_n_blocks} complete blocks from the "
            f"resolved frame limit, observed {n_blocks}.")

    # ------------------------------------------------------------------
    # Materialise block tables. Empty complete blocks are represented in the
    # event table so block SEMs cannot silently omit a zero-event interval.
    # ------------------------------------------------------------------
    pop_rows: List[Dict[str, object]] = []
    for block in range(n_blocks):
        for rcut in cfg.r_cuts_A:
            agg = population.get((block, float(rcut)), RunningMeans())
            pop_rows.append({
                "system": system, "c_M": c_M, "block": block,
                "r_cut_A": float(rcut), "n_observations": int(agg.n_rows),
                **agg.means(),
            })

    hist_rows: List[Dict[str, object]] = []
    # Convert observation counts to within-block probabilities.
    hist_count: Dict[Tuple[int, int], int] = {
        key: agg.n_rows for key, agg in population_hist.items()
        if key[0] < n_blocks
    }
    for block in range(n_blocks):
        total = sum(hist_count.get((block, h), 0)
                    for h in range(cfg.hist_max + 1))
        for h in range(cfg.hist_max + 1):
            n = int(hist_count.get((block, h), 0))
            hist_rows.append({
                "system": system, "c_M": c_M, "block": block,
                "nacc_bin": f">={h}" if h == cfg.hist_max else str(h),
                "n_observations": n,
                "probability": n / total if total else np.nan,
            })

    event_rows: List[Dict[str, object]] = []
    by_fate_rows: List[Dict[str, object]] = []
    gate_rows: List[Dict[str, object]] = []
    for block in range(n_blocks):
        for tc in cfg.commitment_times_ps:
            fc = fate_counts.get((block, float(tc)), FateCounter())
            overall = event_overall.get((block, float(tc)), RunningMeans())
            event_rows.append({
                "system": system, "c_M": c_M, "n_OH": n_oh,
                "block": block, "commitment_ps": float(tc),
                "Gamma_raw_per_OH_ps": fc.n_total / (n_oh * prm.block_ps),
                **fc.record(), **overall.means(),
            })
            for fate in ALL_FATES:
                for rcut in cfg.r_cuts_A:
                    agg = by_fate.get(
                        (block, float(tc), fate, float(rcut)), RunningMeans()
                    )
                    if agg.n_rows == 0:
                        continue
                    by_fate_rows.append({
                        "system": system, "c_M": c_M, "block": block,
                        "commitment_ps": float(tc), "fate": fate,
                        "r_cut_A": float(rcut), "n_events": int(agg.n_rows),
                        **agg.means(),
                    })
            for gate in GATES:
                for state in (0, 1):
                    gc = gate_counts.get(
                        (block, float(tc), gate, state), FateCounter()
                    )
                    if gc.n_total == 0:
                        continue
                    gate_rows.append({
                        "system": system, "c_M": c_M, "block": block,
                        "commitment_ps": float(tc), "gate": gate,
                        "state": int(state), **gc.record(),
                    })

    complete_classifiable = sum(
        fc.counts.get(f, 0)
        for (b, tc), fc in fate_counts.items()
        if b < n_blocks and np.isclose(tc, primary_tc)
        for f in FATES
    )
    primary_total = sum(
        fc.n_total for (b, tc), fc in fate_counts.items()
        if b < n_blocks and np.isclose(tc, primary_tc)
    )
    alias_values: List[float] = []
    for (b, tc, fate, rcut), agg in by_fate.items():
        if (b < n_blocks and np.isclose(tc, primary_tc)
                and np.isclose(rcut, canonical_r)
                and fate in FATES
                and agg.counts.get("set_walker_disagree", 0)):
            alias_values.extend([
                agg.sums["set_walker_disagree"]
                / agg.counts["set_walker_disagree"]
            ])

    diagnostics = pd.DataFrame([{
        "system": system,
        "c_M": c_M,
        "n_OH": n_oh,
        "n_frames": n_frames,
        "n_complete_blocks": n_blocks,
        "n_events_all_frames": n_events,
        "n_events_complete_blocks": n_complete_events,
        "n_events_catalogued": n_event_catalogued,
        "n_primary_events_complete": primary_total,
        "n_primary_classifiable_complete": complete_classifiable,
        "n_cross_block_boundary_events": n_cross_boundary,
        "n_transfer_H_nonunique": n_transfer_h_nonunique,
        "fallback_frames": fallback,
        "fallback_fraction": fallback / n_frames if n_frames else np.nan,
        "n_mismatch_frames": mismatch,
        "n_unknown_walker_events": unknown_walker,
        "event_fingerprint_sha256_all": fingerprint_all.hexdigest(),
        "event_fingerprint_sha256_complete": fingerprint_complete.hexdigest(),
        "event_catalogue_written": int(write_events),
        "event_catalogue_path": str(event_path) if write_events else "",
        "primary_commitment_ps": primary_tc,
        "canonical_r_cut_A": canonical_r,
        "max_set_walker_disagreement_blockmean": (
            float(np.nanmax(alias_values)) if alias_values else np.nan
        ),
    }])

    print(
        f"  {system}: {n_frames:,} frames, {n_blocks} complete blocks, "
        f"{n_events:,} raw events ({n_complete_events:,} complete-block)",
        flush=True
    )
    print(
        f"  {system}: fingerprint complete = "
        f"{fingerprint_complete.hexdigest()}", flush=True
    )

    return {
        "population_blocks": pd.DataFrame(pop_rows),
        "population_hist_blocks": pd.DataFrame(hist_rows),
        "event_blocks": pd.DataFrame(event_rows),
        "by_fate_blocks": pd.DataFrame(by_fate_rows),
        "gate_blocks": pd.DataFrame(gate_rows),
        "diagnostics": diagnostics,
    }


# =============================================================================
# Invariants
# =============================================================================


def build_invariants(parts: Dict[str, pd.DataFrame], prm: D.Params,
                     cfg: Stage3Config, check_reference: bool) -> D.InvariantSet:
    inv = D.InvariantSet(STAGE)
    diag = parts.get("diagnostics", pd.DataFrame())
    ev = parts.get("event_blocks", pd.DataFrame())
    pop = parts.get("population_blocks", pd.DataFrame())
    fate = parts.get("by_fate_blocks", pd.DataFrame())

    def complete_series():
        if diag.empty:
            return False, "no diagnostics"
        got = set(diag["system"])
        wanted = set(D.SYSTEM_ORDER)
        return got == wanted, f"found={sorted(got)}"
    inv.add("concentration_series_complete", "all six systems", complete_series,
            fatal=check_reference)

    def identity_ok():
        if diag.empty:
            return False, "no diagnostics"
        mm = int(diag["n_mismatch_frames"].sum())
        uk = int(diag["n_unknown_walker_events"].sum())
        fb = float(diag["fallback_fraction"].max())
        return (mm == 0 and uk == 0 and fb < 1e-3), (
            f"mismatch={mm}, unknown={uk}, max fallback={fb:.2e}")
    inv.add("identity_and_pairing", "continuous walkers remain well-defined",
            identity_ok, fatal=True)

    def catalogue_ok():
        if diag.empty:
            return False, "no diagnostics"
        n = int(diag["n_events_all_frames"].sum())
        nw = int(diag["n_events_catalogued"].sum())
        hashes = diag["event_fingerprint_sha256_complete"].astype(str)
        return (n == nw and hashes.str.len().eq(64).all()), (
            f"catalogued={nw:,}/{n:,}; fingerprints={hashes.str.len().tolist()}")
    inv.add("event_catalogue_complete", "shared Stage 3-5 event source",
            catalogue_ok, fatal=check_reference)

    def fate_closure():
        if ev.empty:
            return False, "no event blocks"
        lhs = ev[[f"N_{f}" for f in ALL_FATES]].sum(axis=1)
        err = float(np.max(np.abs(lhs - ev["n_events"])))
        return err == 0, f"max count closure error={err:g}"
    inv.add("fate_count_closure", "every event receives one fate per tc",
            fate_closure, fatal=True)

    def probability_closure():
        if ev.empty:
            return False, "no event blocks"
        p = ev[[f"P_{f}" for f in ALL_FATES]].sum(axis=1)
        p = p[ev["n_events"] > 0]
        err = float(np.max(np.abs(p - 1.0))) if len(p) else np.nan
        return (len(p) > 0 and err < 1e-12), f"max |sumP-1|={err:.2e}"
    inv.add("fate_probability_closure", "fate probabilities sum to one",
            probability_closure, fatal=True)

    def rate_reference():
        if not check_reference:
            return True, "skipped"
        if ev.empty:
            return False, "no event blocks"
        g = ev[np.isclose(ev["commitment_ps"], prm.commitment_ps)]
        rates = g.groupby("c_M")["Gamma_raw_per_OH_ps"].mean()
        bad = []
        for c, x in rates.items():
            ref = D.REFERENCE["Gamma_raw"].get(round(float(c), 2))
            if ref is None:
                continue
            dev = 100.0 * (float(x) - ref) / ref
            # Stage 3 uses continuous event detection. Stage 1 resets at block
            # boundaries, producing at most N_OH events difference per system.
            if abs(dev) > 0.01:
                bad.append(f"{c:g}M {dev:+.4f}%")
        return (not bad), ("continuous rates match Stage 1 within 0.01%"
                           if not bad else "; ".join(bad))
    inv.add("raw_rate_matches_stage1", "same physical raw event sequence",
            rate_reference, fatal=check_reference)

    def population_complete():
        if pop.empty:
            return False, "no population data"
        expected = len(cfg.r_cuts_A)
        counts = pop.groupby(["system", "block"])["r_cut_A"].nunique()
        return bool((counts == expected).all()), (
            f"expected {expected} cutoffs; min/max={counts.min()}/{counts.max()}")
    inv.add("population_cutoff_grid_complete", "every block has every cutoff",
            population_complete, fatal=True)

    def cutoff_independent():
        if fate.empty:
            return False, "no fate data"
        primary = fate[
            np.isclose(fate["commitment_ps"], prm.commitment_ps)
            & fate["fate"].isin(FATES)
        ]
        if primary.empty:
            return False, "no primary classifiable rows"
        bad = 0.0
        for (_s, b, f), g in primary.groupby(["system", "block", "fate"]):
            if len(g) < 2:
                continue
            for col in ["pre_nacc", "pre_low_coord", "d_AB_pre_A",
                        "B_to_A_angle_deg_pre"]:
                if col in g:
                    bad = max(bad, float(g[col].max() - g[col].min()))
        return bad < 1e-12, f"max cutoff-independent spread={bad:.2e}"
    inv.add("cutoff_independent_fields_stable", "cutoff scan does not alter nacc",
            cutoff_independent, fatal=True)

    def end_events():
        if ev.empty:
            return False, "no event blocks"
        g = ev[np.isclose(ev["commitment_ps"], max(cfg.commitment_times_ps))]
        nend = int(g["N_end"].sum())
        return nend == 0, f"complete-block end events={nend}"
    inv.add("commitment_windows_complete", "partial tail resolves all retained events",
            end_events, fatal=True)

    def aliasing():
        if diag.empty:
            return False, "no diagnostics"
        x = pd.to_numeric(
            diag["max_set_walker_disagreement_blockmean"], errors="coerce"
        ).dropna()
        vmax = float(x.max()) if len(x) else 0.0
        return vmax < 0.05, f"max block-mean set/walker disagreement={vmax:.3%}"
    inv.add("identity_aliasing_small", "walker fate is required at high concentration",
            aliasing)

    return inv


# =============================================================================
# CLI and main
# =============================================================================


def add_stage3_arguments(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--commitment-times-ps", nargs="+", type=float,
                    default=list(DEFAULT_COMMITMENT_TIMES_PS))
    ap.add_argument("--r-cuts-A", nargs="+", type=float,
                    default=list(DEFAULT_R_CUTS_A))
    ap.add_argument("--low-coord-max", type=int, default=DEFAULT_LOW_COORD_MAX)
    ap.add_argument("--hist-max", type=int, default=DEFAULT_HIST_MAX)


def config_from_args(args: argparse.Namespace) -> Stage3Config:
    return Stage3Config(
        commitment_times_ps=tuple(float(x) for x in args.commitment_times_ps),
        r_cuts_A=tuple(float(x) for x in args.r_cuts_A),
        low_coord_max=int(args.low_coord_max),
        hist_max=int(args.hist_max),
    )


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Stage 3: pre-transfer solvation gate and walker-resolved fate.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--root", default=".")
    ap.add_argument("--systems", nargs="+", default=D.SYSTEM_ORDER)
    ap.add_argument("--trajectory-name", default="md_trajectory.xyz")
    ap.add_argument("--outdir", default="results/tables/stage3_transfer_gate")
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--progress", type=int, default=200000)
    ap.add_argument("--write-events", action="store_true")
    ap.add_argument("--no-reference-checks", action="store_true")
    ap.add_argument("--show-config", action="store_true")
    add_stage3_arguments(ap)
    D.Params.add_arguments(ap)
    args = ap.parse_args()

    prm = D.Params.from_args(args)
    cfg = config_from_args(args)
    cfg.validate(prm)
    variant = cfg.variant_tag(prm)

    if args.show_config:
        print(f"definitions version : {D.__version__}")
        print(f"stage3 variant tag : {variant}")
        print(f"stage0 params      : {json.dumps(prm.to_dict(), sort_keys=True)}")
        print(f"stage3 config      : {json.dumps(cfg.to_dict(), sort_keys=True)}")
        print(f"stage0 digest      : {prm.parameter_digest()}")
        print(f"stage3 digest      : {cfg.digest()}")
        return

    root = Path(args.root).resolve()
    base = Path(args.outdir)
    variant_dir = base / variant
    variant_dir.mkdir(parents=True, exist_ok=True)

    print("#" * 100)
    print(f"STAGE 3 — TRANSFER GATE v{STAGE_VERSION} "
          f"(definitions v{D.__version__})")
    print(f"  variant : {variant}")
    print(f"  output  : {variant_dir}/<system>/")
    print("#" * 100, flush=True)

    merged: Dict[str, List[pd.DataFrame]] = defaultdict(list)
    for system in args.systems:
        if system not in D.SYSTEM_ORDER:
            raise KeyError(f"Unknown system {system!r}")
        system_dir = variant_dir / system
        system_dir.mkdir(parents=True, exist_ok=True)
        result = analyse_system(
            system, root, args.trajectory_name, prm, cfg, system_dir,
            args.max_frames, args.progress, args.write_events
        )
        for key, table in result.items():
            if table is not None and not table.empty:
                path = system_dir / f"stage3_{key}.csv"
                table.to_csv(path, index=False)
                print(f"  wrote {path}  rows={len(table):,}")
                merged[key].append(table)
        D.write_provenance(system_dir, STAGE, prm, {
            "system": system,
            "stage3_source_version": STAGE_VERSION,
            "stage3_source_sha256": SOURCE_SHA256,
            "stage3_config": cfg.to_dict(),
            "stage3_config_sha256": cfg.digest(),
            "stage3_variant_tag": variant,
            "frame_convention": "pre-event descriptors at t-1; event at t",
            "walker_convention": "continuous over full trajectory",
            "event_block_convention": "event frame // block_frames",
            "event_catalogue": "stage3_events.csv.gz" if args.write_events else None,
        })

    combined = {
        key: pd.concat(parts, ignore_index=True)
        for key, parts in merged.items() if parts
    }
    D.write_provenance(variant_dir, STAGE, prm, {
        "systems": args.systems,
        "stage3_source_version": STAGE_VERSION,
        "stage3_source_sha256": SOURCE_SHA256,
        "stage3_config": cfg.to_dict(),
        "stage3_config_sha256": cfg.digest(),
        "stage3_variant_tag": variant,
    })

    check_reference = not (
        args.no_reference_checks or args.max_frames is not None
        or set(args.systems) != set(D.SYSTEM_ORDER)
    )
    if not check_reference:
        print("\nNOTE: production reference checks disabled. Not lockable.")
    inv = build_invariants(combined, prm, cfg, check_reference)
    inv.run(verbose=True)
    tag = ("_".join(args.systems) if len(args.systems) <= 2
           else f"{len(args.systems)}systems")
    inv.to_frame().to_csv(
        variant_dir / f"stage3_invariants_{tag}.csv", index=False
    )
    print(f"\nSTAGE 3 complete -> {variant_dir}/<system>/")


if __name__ == "__main__":
    main()
