#!/usr/bin/env python3
"""One-pass AEM hydroxide-defect calculator.

The calculator never forces the aqueous OH count. It assigns every H to its
nearest chemically plausible parent, maintains a nominal eight-defect ledger,
tracks persistent aqueous walkers with censored membrane intervals, and writes
an HDF5 cache plus a raw-event catalogue for trajectory-free postprocessing.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import re
import sys
import time
from pathlib import Path

import h5py
import numpy as np
from numba import njit
from scipy.optimize import linear_sum_assignment

VERSION = "0.4.0"
STEP_RE = re.compile(r"Timestep:\s*(-?\d+)")


def load_config(path: Path) -> dict:
    cfg = json.loads(path.read_text())
    required = [
        "system_id", "trajectory", "pbc", "output_root", "max_frames",
        "saved_dt_fs", "polymer_atoms", "expected_atoms",
        "expected_polymer_h", "expected_aqueous_o", "nominal_defects",
        "oh_cutoff_A", "ch_cutoff_A", "block_ps",
    ]
    missing = [key for key in required if key not in cfg]
    if missing:
        raise ValueError(f"Missing configuration keys: {missing}")
    return cfg


def sha256(path: Path, chunk: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for data in iter(lambda: handle.read(chunk), b""):
            digest.update(data)
    return digest.hexdigest()


def mic_vector(delta: np.ndarray, cell: np.ndarray, inv_cell: np.ndarray) -> np.ndarray:
    frac = delta @ inv_cell
    frac -= np.rint(frac)
    return frac @ cell


def mic_vectors(delta: np.ndarray, box: np.ndarray) -> np.ndarray:
    """Minimum-image vectors for the orthorhombic cells accepted here."""
    return delta - box * np.rint(delta / box)


def donor_angle_deg(donor_o, hydrogen, acceptor_o, box):
    """O(donor)-H...O(acceptor) angle at H under minimum image."""
    v1 = mic_vectors(donor_o - hydrogen, box)
    v2 = mic_vectors(acceptor_o - hydrogen, box)
    den = float(np.linalg.norm(v1) * np.linalg.norm(v2))
    if den == 0.0:
        return np.nan
    cosine = float(np.clip(np.dot(v1, v2) / den, -1.0, 1.0))
    return float(np.degrees(np.arccos(cosine)))


def hydrogen_parent_index(state):
    """Cache H-index lists by covalent parent atom for one classified frame."""
    cached = state.get("_hydrogen_parent_index")
    if cached is None:
        cached = {}
        for local_h, (kind, parent) in enumerate(zip(state["kind"], state["parent"])):
            if int(kind) == 1 and int(parent) >= 0:
                cached.setdefault(int(parent), []).append(int(local_h))
        state["_hydrogen_parent_index"] = cached
    return cached


def aqueous_candidate_geometry(
    carrier, coords, state, h_ids, aq_o_ids, box, max_distance,
):
    """Return geometric donor candidates around an aqueous defect carrier.

    Every aqueous oxygen inside ``max_distance`` is retained.  The maximum
    O-H...O angle over hydrogens covalently assigned to that oxygen permits
    trajectory-free distance and H-bond null models at arbitrary stricter
    cutoffs during postprocessing.
    """
    carrier = int(carrier)
    others = aq_o_ids[aq_o_ids != carrier]
    delta = mic_vectors(coords[others] - coords[carrier], box)
    distances = np.linalg.norm(delta, axis=1)
    rows = []
    parent_index = hydrogen_parent_index(state)
    for oxygen, distance in zip(others[distances <= max_distance], distances[distances <= max_distance]):
        local_h = parent_index.get(int(oxygen), ())
        angles = [
            donor_angle_deg(coords[int(oxygen)], coords[int(h_ids[ih])], coords[carrier], box)
            for ih in local_h
        ]
        finite = [x for x in angles if np.isfinite(x)]
        rows.append({
            "candidate_o_atom": int(oxygen),
            "oo_distance_A": float(distance),
            "max_donor_angle_deg": float(max(finite)) if finite else np.nan,
            "candidate_h_count": int(len(local_h)),
        })
    return rows


def site_environment(
    site_atom, coords, state, h_ids, aq_o_ids, polymer_o_ids, n_ids,
    polymer_heavy_ids, box, cfg,
):
    """Compact, chemistry-aware environment around one oxygen site."""
    site_atom = int(site_atom)
    hbond_r = float(cfg.get("environment_hbond_distance_A", 3.3))
    hbond_angle = float(cfg.get("environment_hbond_angle_deg", 130.0))
    shell_r = float(cfg.get("environment_shell_A", 4.3))
    n_contact_r = float(cfg.get("environment_n_contact_A", 4.0))

    candidates = aqueous_candidate_geometry(
        site_atom, coords, state, h_ids, aq_o_ids, box,
        float(cfg.get("environment_candidate_max_distance_A", 3.5)),
    )
    donor_ids = {
        int(x["candidate_o_atom"])
        for x in candidates
        if x["oo_distance_A"] <= hbond_r
        and np.isfinite(x["max_donor_angle_deg"])
        and x["max_donor_angle_deg"] >= hbond_angle
    }

    site_h = hydrogen_parent_index(state).get(site_atom, ())
    aq_acceptors = set()
    polymer_acceptors = set()
    for ih in site_h:
        h = int(h_ids[ih])
        for targets, sink in ((aq_o_ids, aq_acceptors), (polymer_o_ids, polymer_acceptors)):
            for target in targets:
                target = int(target)
                if target == site_atom:
                    continue
                oo = mic_vectors(coords[target] - coords[site_atom], box)
                if float(np.linalg.norm(oo)) > hbond_r:
                    continue
                angle = donor_angle_deg(coords[site_atom], coords[h], coords[target], box)
                if np.isfinite(angle) and angle >= hbond_angle:
                    sink.add(target)

    aq_other = aq_o_ids[aq_o_ids != site_atom]
    aq_dist = np.linalg.norm(mic_vectors(coords[aq_other] - coords[site_atom], box), axis=1)
    n_dist = np.linalg.norm(mic_vectors(coords[n_ids] - coords[site_atom], box), axis=1) if len(n_ids) else np.array([])
    heavy_dist = (
        np.linalg.norm(mic_vectors(coords[polymer_heavy_ids] - coords[site_atom], box), axis=1)
        if len(polymer_heavy_ids) else np.array([])
    )
    n_contacts = n_ids[n_dist <= n_contact_r] if len(n_dist) else np.array([], dtype=int)
    unique_water = donor_ids | aq_acceptors
    return {
        "o_h_count": int(state["o_count"][site_atom]),
        "aq_shell_count": int(np.sum(aq_dist <= shell_r)),
        "water_hbond_donors": int(len(donor_ids)),
        "water_hbond_acceptors": int(len(aq_acceptors)),
        "water_hbond_partners": int(len(unique_water)),
        "polymer_hbond_acceptors": int(len(polymer_acceptors)),
        "nearest_n_A": float(np.min(n_dist)) if len(n_dist) else np.nan,
        "n_n_contacts": int(len(n_contacts)),
        "n_contact_ids": ";".join(map(str, map(int, n_contacts))),
        "nearest_polymer_heavy_A": float(np.min(heavy_dist)) if len(heavy_dist) else np.nan,
    }


def prefixed_environment(prefix, site_atom, *args):
    values = site_environment(site_atom, *args)
    return {f"{prefix}_{key}": value for key, value in values.items()}


@njit(cache=True)
def _d2_mic(a0, a1, a2, b0, b1, b2, box):
    x = a0 - b0
    y = a1 - b1
    z = a2 - b2
    x -= box[0] * np.rint(x / box[0])
    y -= box[1] * np.rint(y / box[1])
    z -= box[2] * np.rint(z / box[2])
    return x * x + y * y + z * z


@njit(cache=True)
def assign_h_parents(coords, h_ids, o_ids, ref_c_ids, box, oh_cut, ch_cut):
    """Return nearest parent atom, parent kind (1=O, 2=reference C), distance,
    stretched flag, and number of covalent candidates.

    Polymer H atoms that are C-bound in frame zero retain that reference C as
    their only C candidate. Every H competes against all oxygen atoms. This
    detects C-H -> O-H degradation without assigning intact C-H atoms to remote
    oxygens. A pristine topology is still required to locate defects already
    present before frame zero.
    """
    n_h = len(h_ids)
    parent = np.empty(n_h, np.int32)
    kind = np.empty(n_h, np.int8)
    distance = np.empty(n_h, np.float64)
    stretched = np.empty(n_h, np.int8)
    candidates = np.empty(n_h, np.int16)
    oh2 = oh_cut * oh_cut
    ch2 = ch_cut * ch_cut
    for ih in range(n_h):
        h = h_ids[ih]
        best_d2 = 1.0e300
        best_o = -1
        nc = 0
        for jo in range(len(o_ids)):
            o = o_ids[jo]
            d2 = _d2_mic(
                coords[h, 0], coords[h, 1], coords[h, 2],
                coords[o, 0], coords[o, 1], coords[o, 2], box,
            )
            if d2 < best_d2:
                best_d2 = d2
                best_o = o
            if d2 <= oh2:
                nc += 1
        c = ref_c_ids[ih]
        c_d2 = 1.0e300
        if c >= 0:
            c_d2 = _d2_mic(
                coords[h, 0], coords[h, 1], coords[h, 2],
                coords[c, 0], coords[c, 1], coords[c, 2], box,
            )
            if c_d2 <= ch2:
                nc += 1
        if c >= 0 and c_d2 < best_d2:
            parent[ih] = c
            kind[ih] = 2
            distance[ih] = math.sqrt(c_d2)
            stretched[ih] = 1 if c_d2 > ch2 else 0
        else:
            parent[ih] = best_o
            kind[ih] = 1
            distance[ih] = math.sqrt(best_d2)
            stretched[ih] = 1 if best_d2 > oh2 else 0
        candidates[ih] = nc
    return parent, kind, distance, stretched, candidates


def read_frame(handle, expected_atoms: int, first: bool = False):
    line = handle.readline()
    while line and not line.strip():
        line = handle.readline()
    if not line:
        return None
    natoms = int(line)
    if natoms != expected_atoms:
        raise RuntimeError(f"Expected {expected_atoms} atoms, found {natoms}")
    comment = handle.readline().rstrip("\n")
    match = STEP_RE.search(comment)
    step = int(match.group(1)) if match else -1
    symbols = np.empty(natoms, dtype="U2") if first else None
    coords = np.empty((natoms, 3), dtype=np.float64)
    for atom in range(natoms):
        fields = handle.readline().split()
        if len(fields) < 4:
            raise RuntimeError(f"Truncated frame at atom {atom}")
        if first:
            symbols[atom] = fields[0]
        coords[atom] = (float(fields[1]), float(fields[2]), float(fields[3]))
    return step, symbols, coords


def infer_reference_c(symbols, coords, h_ids, o_ids, polymer_atoms, box, ch_cut):
    polymer_c = np.flatnonzero((np.arange(len(symbols)) < polymer_atoms) & (symbols == "C"))
    ref = np.full(len(h_ids), -1, dtype=np.int32)
    for ih, h in enumerate(h_ids):
        if h >= polymer_atoms:
            continue
        delta = coords[polymer_c] - coords[h]
        delta -= box * np.rint(delta / box)
        d2 = np.einsum("ij,ij->i", delta, delta)
        j = int(np.argmin(d2))
        if d2[j] <= ch_cut * ch_cut:
            ref[ih] = int(polymer_c[j])
    return ref


def classify_frame(symbols, coords, h_ids, o_ids, aq_o_ids, ref_c_ids, cfg, box):
    parent, kind, distance, stretched, candidates = _assign(
        coords, h_ids, o_ids, ref_c_ids, box,
        float(cfg["oh_cutoff_A"]), float(cfg["ch_cutoff_A"]),
    )
    o_count = np.zeros(len(symbols), dtype=np.int16)
    o_parent = kind == 1
    np.add.at(o_count, parent[o_parent], 1)
    aq_count = o_count[aq_o_ids]
    oh_sites = aq_o_ids[aq_count == 1].astype(np.int32)
    n_h_on_polymer = int(np.sum(parent < int(cfg["polymer_atoms"])))
    n_mem = int(cfg["expected_polymer_h"]) - n_h_on_polymer
    aqueous_deficit = int(np.sum(2 - aq_count))
    ledger = aqueous_deficit + n_mem
    return {
        "parent": parent,
        "kind": kind,
        "distance": distance,
        "stretched": int(np.sum(stretched)),
        "shared": int(np.sum(candidates > 1)),
        "o_count": o_count,
        "oh_sites": np.sort(oh_sites),
        "n_aq_1h": int(len(oh_sites)),
        "n_mem": n_mem,
        "aqueous_deficit": aqueous_deficit,
        "n_carriers": aqueous_deficit,
        "ledger": ledger,
    }


def match_cored_sites(old_sites, candidate_sites, target_count, prev_coords, coords, cell, inv_cell):
    """Continuity-core instantaneous 1H topology to the conserved carrier count.

    A nearest-parent dividing surface can briefly create an extra 1H oxygen
    together with a compensating 0H/3H motif.  We therefore match only
    `target_count = aqueous proton deficit` sites and leave excess candidates
    as topology diagnostics, not new charge carriers.
    """
    old_sites = list(map(int, old_sites))
    candidate_sites = list(map(int, candidate_sites))
    if len(candidate_sites) < target_count:
        raise RuntimeError(
            f"Only {len(candidate_sites)} singly protonated sites for {target_count} aqueous carriers"
        )
    if not old_sites:
        return [], [], candidate_sites[:target_count], candidate_sites[target_count:]
    cost = np.empty((len(old_sites), len(candidate_sites)), dtype=float)
    for i, old in enumerate(old_sites):
        d = mic_vector(coords[candidate_sites] - prev_coords[old], cell, inv_cell)
        cost[i] = np.einsum("ij,ij->i", d, d)
    rr, cc = linear_sum_assignment(cost)
    assigned = sorted(
        ((float(cost[i, j]), old_sites[i], candidate_sites[j]) for i, j in zip(rr, cc)),
        key=lambda x: x[0],
    )
    keep = min(len(old_sites), target_count)
    pairs = [(old, new) for _, old, new in assigned[:keep]]
    used_old = {old for old, _ in pairs}
    used_new = {new for _, new in pairs}
    captures = [old for old in old_sites if old not in used_old]
    unmatched_new = [new for new in candidate_sites if new not in used_new]
    n_release = target_count - len(pairs)
    releases = unmatched_new[:n_release]
    extras = unmatched_new[n_release:]
    return pairs, captures, releases, extras


def active_site_walker_map(active, site, frame):
    """Snapshot the pre-update mapping from active oxygen sites to walkers.

    Several walkers may change sites in one frame, including swaps and cycles.
    Resolving later events against a site array that has already been updated
    can create transient duplicate site labels and misidentify the walker.
    """
    lookup = {}
    for walker in np.flatnonzero(active):
        oxygen = int(site[walker])
        if oxygen < 0:
            raise RuntimeError(
                f"Frame {frame}: active walker {int(walker)} has inactive site {oxygen}"
            )
        if oxygen in lookup:
            raise RuntimeError(
                f"Frame {frame}: duplicate active walkers at O atom {oxygen}: "
                f"{lookup[oxygen]} and {int(walker)}"
            )
        lookup[oxygen] = int(walker)
    return lookup


class H5Buffer:
    def __init__(self, h5, nmax, nwalkers, chunk):
        self.h5 = h5
        self.chunk = int(chunk)
        c = min(self.chunk, nmax)
        h5.require_group("frames")
        h5.require_group("walkers")
        self.ds = {
            "step": h5.create_dataset("frames/step", (nmax,), maxshape=(None,), dtype="i8", chunks=(c,)),
            "source_frame": h5.create_dataset("frames/source_frame", (nmax,), maxshape=(None,), dtype="i8", chunks=(c,)),
            "segment_id": h5.create_dataset("frames/segment_id", (nmax,), maxshape=(None,), dtype="i2", chunks=(c,)),
            "segment_frame": h5.create_dataset("frames/segment_frame", (nmax,), maxshape=(None,), dtype="i8", chunks=(c,)),
            "n_aq": h5.create_dataset("frames/n_aq", (nmax,), maxshape=(None,), dtype="i1", chunks=(c,)),
            "n_aq_1h": h5.create_dataset("frames/n_aq_1h", (nmax,), maxshape=(None,), dtype="i1", chunks=(c,)),
            "aqueous_deficit": h5.create_dataset("frames/aqueous_proton_deficit", (nmax,), maxshape=(None,), dtype="i1", chunks=(c,)),
            "n_mem": h5.create_dataset("frames/n_mem", (nmax,), maxshape=(None,), dtype="i1", chunks=(c,)),
            "ledger": h5.create_dataset("frames/ledger", (nmax,), maxshape=(None,), dtype="i1", chunks=(c,)),
            "stretched": h5.create_dataset("frames/n_stretched", (nmax,), maxshape=(None,), dtype="i2", chunks=(c,)),
            "shared": h5.create_dataset("frames/n_shared", (nmax,), maxshape=(None,), dtype="i2", chunks=(c,)),
            "site": h5.create_dataset("walkers/site_atom", (nmax, nwalkers), maxshape=(None, nwalkers), dtype="i2", chunks=(c, nwalkers)),
            "active": h5.create_dataset("walkers/active_aqueous", (nmax, nwalkers), maxshape=(None, nwalkers), dtype="?", chunks=(c, nwalkers)),
            "epoch": h5.create_dataset("walkers/epoch", (nmax, nwalkers), maxshape=(None, nwalkers), dtype="i4", chunks=(c, nwalkers)),
            "rtot": h5.create_dataset("walkers/Rtot_A", (nmax, nwalkers, 3), maxshape=(None, nwalkers, 3), dtype="f4", chunks=(c, nwalkers, 3)),
            "rveh": h5.create_dataset("walkers/Rveh_A", (nmax, nwalkers, 3), maxshape=(None, nwalkers, 3), dtype="f4", chunks=(c, nwalkers, 3)),
            "rstr": h5.create_dataset("walkers/Rstr_A", (nmax, nwalkers, 3), maxshape=(None, nwalkers, 3), dtype="f4", chunks=(c, nwalkers, 3)),
        }
        self.data = {key: [] for key in self.ds}
        self.start = 0

    def append(self, **kwargs):
        for key in self.data:
            self.data[key].append(kwargs[key])
        if len(self.data["step"]) >= self.chunk:
            self.flush()

    def flush(self):
        n = len(self.data["step"])
        if not n:
            return
        sl = slice(self.start, self.start + n)
        for key, values in self.data.items():
            self.ds[key][sl] = np.asarray(values)
            values.clear()
        self.start += n

    def finish(self):
        self.flush()
        for dataset in self.ds.values():
            dataset.resize((self.start,) + dataset.shape[1:])


_assign = assign_h_parents


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--trajectory", type=Path, help="testing override")
    parser.add_argument("--pbc", type=Path, help="testing override")
    args = parser.parse_args()
    cfg = load_config(args.config.resolve())
    if args.max_frames is not None:
        cfg["max_frames"] = int(args.max_frames)
    if args.output_root is not None:
        cfg["output_root"] = str(args.output_root.resolve())
    if args.trajectory is not None:
        cfg["trajectory"] = str(args.trajectory.resolve())
    if args.pbc is not None:
        cfg["pbc"] = str(args.pbc.resolve())

    trajectory = Path(cfg["trajectory"])
    pbc_path = Path(cfg["pbc"])
    output = Path(cfg["output_root"])
    output.mkdir(parents=True, exist_ok=True)
    h5_path = output / "AEM_calculator_cache.h5"
    events_path = output / "AEM_raw_events.csv.gz"
    renewal_environment_path = output / "AEM_pair_renewal_environment.csv.gz"
    candidate_geometry_path = output / "AEM_pair_candidate_geometry.csv.gz"
    diagnostics_path = output / "AEM_calculator_diagnostics.json"
    provenance_path = output / "AEM_calculator_provenance.json"

    cell = np.loadtxt(pbc_path, dtype=float)
    if cell.shape != (3, 3):
        raise SystemExit("PBC file must contain a 3x3 cell")
    offdiag = cell - np.diag(np.diag(cell))
    if np.max(np.abs(offdiag)) > 1.0e-10:
        raise SystemExit("AEM workflow v0.4 requires an orthorhombic cell")
    box = np.diag(cell).copy()
    inv_cell = np.linalg.inv(cell)
    max_frames = int(cfg["max_frames"])
    max_source_frames = int(cfg.get("max_source_frames", max_frames))
    skip_source_frames = {int(x) for x in cfg.get("skip_source_frames", [])}
    segment_starts = [int(x) for x in cfg.get("segment_start_source_frames", [0])]
    if not segment_starts or segment_starts[0] != 0 or segment_starts != sorted(set(segment_starts)):
        raise SystemExit("segment_start_source_frames must be sorted, unique, and begin with 0")
    nominal = int(cfg["nominal_defects"])
    polymer_atoms = int(cfg["polymer_atoms"])
    expected_atoms = int(cfg["expected_atoms"])
    strict_ledger = bool(cfg.get("strict_ledger", True))

    t0 = time.time()
    events = []
    counters = {
        "version": VERSION,
        "frames": 0, "ledger_failures": 0, "population_changes": 0,
        "aq_to_aq": 0, "aq_to_membrane": 0, "membrane_to_aq": 0,
        "max_stretched": 0, "max_shared": 0, "topology_excess_frames": 0,
        "topology_excess_site_frames": 0, "topology_state_changes": 0,
        "source_frames_read": 0, "duplicate_frames_skipped": 0,
        "segment_boundaries": 0,
        "pair_renewals": 0, "pair_renewal_topology_failures": 0,
        "environment_candidate_rows": 0,
    }
    renewal_environment = []
    candidate_geometry = []

    with trajectory.open("rt", encoding="utf-8") as handle:
        first = read_frame(handle, expected_atoms, first=True)
        if first is None:
            raise SystemExit("Empty trajectory")
        step, symbols, coords = first
        atom_ids = np.arange(expected_atoms)
        h_ids = np.flatnonzero(symbols == "H").astype(np.int32)
        o_ids = np.flatnonzero(symbols == "O").astype(np.int32)
        aq_o_ids = np.flatnonzero((atom_ids >= polymer_atoms) & (symbols == "O")).astype(np.int32)
        polymer_o_ids = np.flatnonzero((atom_ids < polymer_atoms) & (symbols == "O")).astype(np.int32)
        n_ids = np.flatnonzero((atom_ids < polymer_atoms) & (symbols == "N")).astype(np.int32)
        polymer_heavy_ids = np.flatnonzero(
            (atom_ids < polymer_atoms) & (symbols != "H")
        ).astype(np.int32)
        if len(aq_o_ids) != int(cfg["expected_aqueous_o"]):
            raise SystemExit(f"Expected {cfg['expected_aqueous_o']} aqueous O, found {len(aq_o_ids)}")
        ref_c = infer_reference_c(
            symbols, coords, h_ids, o_ids, polymer_atoms, box,
            float(cfg["ch_cutoff_A"]),
        )
        n_ref_c = int(np.sum(ref_c >= 0))
        if n_ref_c > int(cfg["expected_polymer_h"]):
            raise SystemExit("Inferred too many reference C-H bonds")

        state = classify_frame(symbols, coords, h_ids, o_ids, aq_o_ids, ref_c, cfg, box)
        if strict_ledger and state["ledger"] != nominal:
            raise SystemExit(f"Frame 0 defect ledger is {state['ledger']}, expected {nominal}")
        if state["n_aq_1h"] < state["n_carriers"]:
            raise SystemExit("Frame 0 has fewer 1H sites than conserved aqueous carriers")

        site = np.full(nominal, -1, dtype=np.int16)
        active = np.zeros(nominal, dtype=bool)
        epoch = np.zeros(nominal, dtype=np.int32)
        for walker, oxygen in enumerate(state["oh_sites"][:state["n_carriers"]]):
            site[walker] = int(oxygen)
            active[walker] = True
            epoch[walker] = 1
        rtot = np.zeros((nominal, 3), dtype=np.float64)
        rveh = np.zeros_like(rtot)
        rstr = np.zeros_like(rtot)
        # Last unordered transfer edge for online pair-renewal detection.
        last_edge = np.full((nominal, 2), -1, dtype=np.int32)

        with h5py.File(h5_path, "w") as h5:
            h5.attrs["schema_version"] = VERSION
            h5.attrs["system_id"] = cfg["system_id"]
            h5.attrs["saved_dt_fs"] = float(cfg["saved_dt_fs"])
            h5.attrs["nominal_defects"] = nominal
            h5.attrs["cell_A"] = cell
            h5.require_group("topology")
            h5.create_dataset("topology/symbols", data=np.asarray(symbols, dtype="S2"))
            h5.create_dataset("topology/h_atom_ids", data=h_ids)
            h5.create_dataset("topology/o_atom_ids", data=o_ids)
            h5.create_dataset("topology/aqueous_o_atom_ids", data=aq_o_ids)
            h5.create_dataset("topology/polymer_o_atom_ids", data=polymer_o_ids)
            h5.create_dataset("topology/polymer_n_atom_ids", data=n_ids)
            h5.create_dataset("topology/reference_c_for_h", data=ref_c)
            buffer = H5Buffer(h5, max_frames, nominal, int(cfg.get("hdf5_chunk_frames", 2000)))

            def append_frame(current_step, current_state, source_frame, segment_id, segment_frame):
                buffer.append(
                    step=current_step, source_frame=source_frame,
                    segment_id=segment_id, segment_frame=segment_frame,
                    n_aq=current_state["n_carriers"],
                    n_aq_1h=current_state["n_aq_1h"],
                    aqueous_deficit=current_state["aqueous_deficit"],
                    n_mem=current_state["n_mem"], ledger=current_state["ledger"],
                    stretched=current_state["stretched"], shared=current_state["shared"],
                    site=site.copy(), active=active.copy(), epoch=epoch.copy(),
                    rtot=rtot.astype(np.float32), rveh=rveh.astype(np.float32),
                    rstr=rstr.astype(np.float32),
                )

            source_frame = 0
            stored_frame = 0
            segment_id = 0
            segment_frame = 0
            append_frame(step, state, source_frame, segment_id, segment_frame)
            counters["frames"] = 1
            counters["source_frames_read"] = 1
            counters["max_stretched"] = state["stretched"]
            counters["max_shared"] = state["shared"]
            initial_excess = state["n_aq_1h"] - state["n_carriers"]
            counters["topology_excess_frames"] = int(initial_excess > 0)
            counters["topology_excess_site_frames"] = max(initial_excess, 0)
            prev_coords = coords
            prev_state = state

            while source_frame + 1 < max_source_frames:
                record = read_frame(handle, expected_atoms, first=False)
                if record is None:
                    break
                source_frame += 1
                counters["source_frames_read"] += 1
                step, _, coords = record
                if source_frame in skip_source_frames:
                    counters["duplicate_frames_skipped"] += 1
                    continue
                state = classify_frame(symbols, coords, h_ids, o_ids, aq_o_ids, ref_c, cfg, box)
                if state["ledger"] != nominal:
                    counters["ledger_failures"] += 1
                    if strict_ledger:
                        raise RuntimeError(
                            f"Defect ledger failure at source frame {source_frame}: "
                            f"{state['ledger']} != {nominal}"
                        )

                stored_frame += 1
                frame = stored_frame
                if source_frame in segment_starts[1:]:
                    segment_id = segment_starts.index(source_frame)
                    segment_frame = 0
                    active[:] = False
                    site[:] = -1
                    epoch[:] += 1
                    rtot[:] = 0.0
                    rveh[:] = 0.0
                    rstr[:] = 0.0
                    last_edge[:] = -1
                    for walker, oxygen in enumerate(state["oh_sites"][:state["n_carriers"]]):
                        active[walker] = True
                        site[walker] = int(oxygen)
                    append_frame(step, state, source_frame, segment_id, segment_frame)
                    counters["frames"] = stored_frame + 1
                    counters["segment_boundaries"] += 1
                    prev_coords = coords
                    prev_state = state
                    continue
                segment_frame += 1

                # Continuous vehicular displacement of every currently aqueous walker.
                for walker in np.flatnonzero(active):
                    old = int(site[walker])
                    dv = mic_vector(coords[old] - prev_coords[old], cell, inv_cell)
                    rveh[walker] += dv
                    rtot[walker] += dv

                old_walkers = np.flatnonzero(active)
                old_sites = [int(site[w]) for w in old_walkers]
                # Keep the identity map fixed throughout this frame's event
                # batch. `pairs` may contain swaps/cycles, so looking up a
                # later old site in the mutating `site` array is ambiguous.
                old_site_to_walker = active_site_walker_map(active, site, frame)
                pairs, captures, releases, extras = match_cored_sites(
                    old_sites, state["oh_sites"], state["n_carriers"],
                    prev_coords, coords, cell, inv_cell,
                )

                for old, new in pairs:
                    walker = old_site_to_walker.get(int(old))
                    if walker is None:
                        raise RuntimeError(f"Frame {frame}: walker lookup failed at O atom {old}")
                    if new == old:
                        continue
                    ds = mic_vector(coords[new] - coords[old], cell, inv_cell)

                    edge = tuple(sorted((int(old), int(new))))
                    previous = tuple(map(int, last_edge[walker]))
                    if previous[0] >= 0 and edge != previous:
                        previous_set = set(previous)
                        edge_set = set(edge)
                        shared = previous_set & edge_set
                        if len(shared) != 1 or int(old) not in shared:
                            counters["pair_renewal_topology_failures"] += 1
                            raise RuntimeError(
                                f"Frame {frame}: invalid pair renewal {previous} -> {edge} "
                                f"for walker {walker}, transfer {old}->{new}"
                            )
                        atom_a = int(old)
                        atom_x = int(next(iter(previous_set - {atom_a})))
                        atom_b = int(new)
                        renewal_id = len(renewal_environment)
                        env_record = {
                            "renewal_id": renewal_id,
                            "event_id": len(events),
                            "frame": frame,
                            "source_frame": source_frame,
                            "step": step,
                            "time_ps": segment_frame * float(cfg["saved_dt_fs"]) / 1000.0,
                            "block": int((segment_frame * float(cfg["saved_dt_fs"]) / 1000.0) // float(cfg["block_ps"])),
                            "segment": segment_id,
                            "segment_frame": segment_frame,
                            "walker": walker,
                            "epoch": int(epoch[walker]),
                            "X_atom": atom_x,
                            "A_atom": atom_a,
                            "B_atom": atom_b,
                            "previous_edge_a": previous[0],
                            "previous_edge_b": previous[1],
                            "current_edge_a": edge[0],
                            "current_edge_b": edge[1],
                        }
                        common_args_pre = (
                            prev_coords, prev_state, h_ids, aq_o_ids,
                            polymer_o_ids, n_ids, polymer_heavy_ids, box, cfg,
                        )
                        common_args_post = (
                            coords, state, h_ids, aq_o_ids,
                            polymer_o_ids, n_ids, polymer_heavy_ids, box, cfg,
                        )
                        for label, atom in (("X", atom_x), ("A", atom_a), ("B", atom_b)):
                            env_record.update(prefixed_environment(f"pre_{label}", atom, *common_args_pre))
                            env_record.update(prefixed_environment(f"post_{label}", atom, *common_args_post))

                        candidates = aqueous_candidate_geometry(
                            atom_a, prev_coords, prev_state, h_ids, aq_o_ids, box,
                            float(cfg.get("environment_candidate_max_distance_A", 3.5)),
                        )
                        for candidate in candidates:
                            candidate_geometry.append({
                                "renewal_id": renewal_id,
                                "event_id": len(events),
                                "frame": frame,
                                "segment": segment_id,
                                "walker": walker,
                                "epoch": int(epoch[walker]),
                                "carrier_atom": atom_a,
                                "target_atom": atom_b,
                                **candidate,
                                "is_actual_target": int(candidate["candidate_o_atom"] == atom_b),
                            })
                        env_record["candidate_count_max_distance"] = len(candidates)
                        env_record["actual_target_in_candidates"] = int(
                            any(x["candidate_o_atom"] == atom_b for x in candidates)
                        )
                        renewal_environment.append(env_record)
                        counters["pair_renewals"] += 1
                        counters["environment_candidate_rows"] += len(candidates)
                    last_edge[walker] = edge

                    rstr[walker] += ds
                    rtot[walker] += ds
                    site[walker] = new
                    events.append({
                        "event_id": len(events), "frame": frame, "step": step,
                        "time_ps": segment_frame * float(cfg["saved_dt_fs"]) / 1000.0,
                        "block": int((segment_frame * float(cfg["saved_dt_fs"]) / 1000.0) // float(cfg["block_ps"])),
                        "source_frame": source_frame, "segment": segment_id, "segment_frame": segment_frame,
                        "walker": walker, "epoch": int(epoch[walker]),
                        "event_type": "aq_to_aq", "old_site_atom": old,
                        "new_site_atom": new, "dstr_x_A": ds[0], "dstr_y_A": ds[1],
                        "dstr_z_A": ds[2], "dstr2_A2": float(np.dot(ds, ds)),
                        "n_aq_before": prev_state["n_carriers"], "n_aq_after": state["n_carriers"],
                    })
                    counters["aq_to_aq"] += 1

                for old in captures:
                    walker = old_site_to_walker.get(int(old))
                    if walker is None:
                        raise RuntimeError(f"Frame {frame}: capture walker lookup failed at {old}")
                    events.append({
                        "event_id": len(events), "frame": frame, "step": step,
                        "time_ps": segment_frame * float(cfg["saved_dt_fs"]) / 1000.0,
                        "block": int((segment_frame * float(cfg["saved_dt_fs"]) / 1000.0) // float(cfg["block_ps"])),
                        "source_frame": source_frame, "segment": segment_id, "segment_frame": segment_frame,
                        "walker": walker, "epoch": int(epoch[walker]),
                        "event_type": "aq_to_membrane", "old_site_atom": old,
                        "new_site_atom": -1, "dstr_x_A": np.nan, "dstr_y_A": np.nan,
                        "dstr_z_A": np.nan, "dstr2_A2": np.nan,
                        "n_aq_before": prev_state["n_carriers"], "n_aq_after": state["n_carriers"],
                    })
                    active[walker] = False
                    site[walker] = -1
                    last_edge[walker] = -1
                    counters["aq_to_membrane"] += 1

                for new in releases:
                    candidates = np.flatnonzero(~active)
                    if len(candidates) == 0:
                        raise RuntimeError(f"Frame {frame}: no inactive walker for release")
                    walker = int(candidates[0])
                    epoch[walker] += 1
                    active[walker] = True
                    site[walker] = new
                    rtot[walker] = 0.0
                    rveh[walker] = 0.0
                    rstr[walker] = 0.0
                    last_edge[walker] = -1
                    events.append({
                        "event_id": len(events), "frame": frame, "step": step,
                        "time_ps": segment_frame * float(cfg["saved_dt_fs"]) / 1000.0,
                        "block": int((segment_frame * float(cfg["saved_dt_fs"]) / 1000.0) // float(cfg["block_ps"])),
                        "source_frame": source_frame, "segment": segment_id, "segment_frame": segment_frame,
                        "walker": walker, "epoch": int(epoch[walker]),
                        "event_type": "membrane_to_aq", "old_site_atom": -1,
                        "new_site_atom": new, "dstr_x_A": np.nan, "dstr_y_A": np.nan,
                        "dstr_z_A": np.nan, "dstr2_A2": np.nan,
                        "n_aq_before": prev_state["n_carriers"], "n_aq_after": state["n_carriers"],
                    })
                    counters["membrane_to_aq"] += 1

                if state["n_carriers"] != prev_state["n_carriers"]:
                    counters["population_changes"] += 1
                excess = state["n_aq_1h"] - state["n_carriers"]
                if excess > 0:
                    counters["topology_excess_frames"] += 1
                    counters["topology_excess_site_frames"] += excess
                prev_excess = prev_state["n_aq_1h"] - prev_state["n_carriers"]
                if excess != prev_excess:
                    counters["topology_state_changes"] += 1
                if int(np.sum(active)) != state["n_carriers"]:
                    raise RuntimeError(
                        f"Frame {frame}: active walkers {np.sum(active)} != aqueous charge {state['n_carriers']}"
                    )
                counters["max_stretched"] = max(counters["max_stretched"], state["stretched"])
                counters["max_shared"] = max(counters["max_shared"], state["shared"])
                append_frame(step, state, source_frame, segment_id, segment_frame)
                counters["frames"] = frame + 1
                prev_coords = coords
                prev_state = state
                progress = int(cfg.get("progress_frames", 25000))
                if progress and (frame + 1) % progress == 0:
                    elapsed = time.time() - t0
                    print(
                        f"frames={frame+1:,} events={len(events):,} "
                        f"N_aq={state['n_carriers']} N_1H={state['n_aq_1h']} "
                        f"elapsed_h={elapsed/3600:.3f}", flush=True,
                    )
            buffer.finish()
            h5.attrs["frames_written"] = counters["frames"]

    if counters["source_frames_read"] != max_source_frames:
        raise RuntimeError(
            f"Read {counters['source_frames_read']} source frames; expected {max_source_frames}"
        )
    expected_stored = max_source_frames - len(skip_source_frames)
    if counters["frames"] != expected_stored:
        raise RuntimeError(
            f"Stored {counters['frames']} frames; expected {expected_stored} after duplicate skips"
        )
    if counters["segment_boundaries"] != len(segment_starts) - 1:
        raise RuntimeError(
            f"Observed {counters['segment_boundaries']} new segments; "
            f"expected {len(segment_starts)-1}"
        )

    event_fields = [
        "event_id", "frame", "step", "time_ps", "block", "walker", "epoch",
        "source_frame", "segment", "segment_frame",
        "event_type", "old_site_atom", "new_site_atom", "dstr_x_A", "dstr_y_A",
        "dstr_z_A", "dstr2_A2", "n_aq_before", "n_aq_after",
    ]
    with gzip.open(events_path, "wt", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=event_fields)
        writer.writeheader()
        writer.writerows(events)

    descriptor_names = [
        "o_h_count", "aq_shell_count", "water_hbond_donors",
        "water_hbond_acceptors", "water_hbond_partners",
        "polymer_hbond_acceptors", "nearest_n_A", "n_n_contacts",
        "n_contact_ids", "nearest_polymer_heavy_A",
    ]
    renewal_fields = [
        "renewal_id", "event_id", "frame", "source_frame", "step",
        "time_ps", "block", "segment", "segment_frame", "walker", "epoch",
        "X_atom", "A_atom", "B_atom", "previous_edge_a", "previous_edge_b",
        "current_edge_a", "current_edge_b",
    ]
    for phase in ("pre", "post"):
        for label in ("X", "A", "B"):
            renewal_fields.extend(f"{phase}_{label}_{name}" for name in descriptor_names)
    renewal_fields.extend(["candidate_count_max_distance", "actual_target_in_candidates"])
    with gzip.open(renewal_environment_path, "wt", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=renewal_fields)
        writer.writeheader()
        writer.writerows(renewal_environment)

    candidate_fields = [
        "renewal_id", "event_id", "frame", "segment", "walker", "epoch",
        "carrier_atom", "target_atom", "candidate_o_atom", "oo_distance_A",
        "max_donor_angle_deg", "candidate_h_count", "is_actual_target",
    ]
    with gzip.open(candidate_geometry_path, "wt", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=candidate_fields)
        writer.writeheader()
        writer.writerows(candidate_geometry)

    counters["walltime_s"] = time.time() - t0
    counters["initial_reference_C_H_bonds"] = n_ref_c
    counters["initial_unresolved_membrane_defects"] = int(cfg["expected_polymer_h"]) - n_ref_c
    counters["cache_sha256"] = sha256(h5_path)
    diagnostics_path.write_text(json.dumps(counters, indent=2, sort_keys=True) + "\n")
    provenance = {
        "version": VERSION, "config": cfg, "config_path": str(args.config.resolve()),
        "config_sha256": sha256(args.config.resolve()),
        "calculator_path": str(Path(__file__).resolve()),
        "calculator_sha256": sha256(Path(__file__).resolve()),
        "source_frames_read": counters["source_frames_read"],
        "stored_frames": counters["frames"],
        "duplicate_frames_skipped": counters["duplicate_frames_skipped"],
        "segment_boundaries": counters["segment_boundaries"],
        "trajectory": str(trajectory), "trajectory_size": trajectory.stat().st_size,
        "pbc": str(pbc_path), "pbc_sha256": sha256(pbc_path),
        "outputs": {
            "cache": str(h5_path), "events": str(events_path),
            "pair_renewal_environment": str(renewal_environment_path),
            "pair_candidate_geometry": str(candidate_geometry_path),
        },
    }
    provenance_path.write_text(json.dumps(provenance, indent=2, sort_keys=True) + "\n")
    print(json.dumps(counters, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
