#!/usr/bin/env python3
"""
P2M_memory_mechanism.py
=======================

Paper-2 validation stage for the exact-return memory mechanism.

This calculator performs three linked analyses without redefining the locked
pair trajectory:

1. join each validated Stage-7c edge triple to its exact Stage-4 entry and
   escape events;
2. construct event-specific uniform-choice null probabilities from the
   transfer partners geometrically available immediately before pair escape;
3. attach pathway-conditioned H-bond, hydroxide-solvation and K-coordination
   descriptors at pair entry and pair escape.

The primary null is deliberately topology aware.  For

    e_(m-1) = {X,A} -> e_m = {A,B} -> e_(m+1),

an exact return is possible only if the escape carrier is the entry vertex A.
If S_i is the set of eligible outside-pair transfer partners of that carrier,

    p_i(null, exact) = I(carrier=A) I(X in S_i) / |S_i|.

Consequently, onward-side escapes contribute zero rather than an artificial
1/|S_i| return probability.  Observed and null probabilities are always
evaluated on the same candidate-support-valid cohort.

Version 0.1.1-candidate.  No publication plot is generated here.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

import numpy as np
import pandas as pd


PROJECT = Path(os.environ.get("KOH_PROJECT_ROOT", ".")).resolve()  # folder holding the KOH results tree
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "koh_events"))
import definitions as D  # noqa: E402


STAGE = "P2_memory_mechanism"
VERSION = "0.1.1-candidate"
FATES = ("onward", "branch_back", "exact_return")

TRANSITION_COLUMNS = [
    "system", "c_M", "walker", "block",
    "prev_episode_id", "current_episode_id", "next_episode_id",
    "prev_edge_lo", "prev_edge_hi", "current_edge_lo", "current_edge_hi",
    "next_edge_lo", "next_edge_hi", "entry_vertex", "exit_vertex",
    "other_vertex", "pair_fate", "current_n_raw", "current_residence_ps",
]

EPISODE_COLUMNS = [
    "episode_id", "walker", "edge_lo", "edge_hi", "entry_event_id",
    "entry_frame", "entry_A", "entry_B", "exit_event_id", "exit_frame",
    "exit_old_site", "exit_new_site", "analysis_eligible", "censored",
]

STAGE4_COLUMNS = [
    "event_id", "frame", "pre_frame", "block", "complete_block", "walker",
    "A_old_O", "B_new_O", "nacc_A_pre", "B_to_A_is_hbond_pre",
    "d_AB_pre_A", "B_to_A_angle_deg_pre",
]


def sha256(path: Path, chunk: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while True:
            b = fh.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def load_config(path: Path) -> Dict[str, object]:
    cfg = json.loads(Path(path).read_text())
    required = [
        "hb_oo_cut_A", "hb_angle_cut_deg", "distance_candidate_cut_A",
        "k_contact_cut_A", "local_shell_cut_A",
        "primary_target_coverage_gate", "null_sensitivity",
    ]
    missing = [k for k in required if k not in cfg]
    if missing:
        raise RuntimeError(f"Configuration missing keys: {missing}")
    if not np.isclose(float(cfg["hb_oo_cut_A"]), float(D.HB_OO_CUT)):
        raise RuntimeError("Primary H-bond O--O cutoff differs from locked Stage 0")
    if not np.isclose(float(cfg["hb_angle_cut_deg"]), float(D.HB_ANGLE_CUT)):
        raise RuntimeError("Primary H-bond angle cutoff differs from locked Stage 0")
    if not np.isclose(float(cfg["k_contact_cut_A"]), float(D.K_CONTACT_CUT)):
        raise RuntimeError("Primary K--O cutoff differs from locked Stage 0")
    rgrid = [float(x) for x in cfg["null_sensitivity"]["oo_cut_A"]]
    agrid = [float(x) for x in cfg["null_sensitivity"]["angle_cut_deg"]]
    if not rgrid or not agrid or min(rgrid) <= 0 or not all(0 < x < 180 for x in agrid):
        raise RuntimeError("Invalid null-sensitivity grid")
    return cfg


def _read_required(path: Path, columns: Sequence[str], label: str) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(path)
    header = pd.read_csv(path, nrows=0, compression="infer")
    missing = [c for c in columns if c not in header.columns]
    if missing:
        raise RuntimeError(f"{label} missing columns {missing}: {path}")
    return pd.read_csv(path, usecols=list(columns), compression="infer", low_memory=False)


def _one_outside(edge_a: Iterable[int], edge_b: Iterable[int], label: str) -> int:
    out = set(map(int, edge_a)) - set(map(int, edge_b))
    if len(out) != 1:
        raise RuntimeError(f"{label}: expected one outside vertex, found {sorted(out)}")
    return int(next(iter(out)))


def build_event_skeleton(
    system: str,
    transitions_path: Path,
    episodes_path: Path,
    stage4_path: Path,
) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Join locked topology triples to exact entry/escape raw events."""
    t = _read_required(transitions_path, TRANSITION_COLUMNS, "Stage7c transitions")
    e = _read_required(episodes_path, EPISODE_COLUMNS, "Stage7 episodes")
    s4 = _read_required(stage4_path, STAGE4_COLUMNS, "Stage4 events")

    if t.empty:
        raise RuntimeError(f"{system}: no Stage7c transition events")
    if t["current_episode_id"].duplicated().any():
        raise RuntimeError(f"{system}: duplicate current_episode_id in Stage7c")
    if e["episode_id"].duplicated().any() or s4["event_id"].duplicated().any():
        raise RuntimeError(f"{system}: duplicate upstream identifiers")

    for c in [
        "walker", "block", "prev_episode_id", "current_episode_id",
        "next_episode_id", "prev_edge_lo", "prev_edge_hi", "current_edge_lo",
        "current_edge_hi", "next_edge_lo", "next_edge_hi", "entry_vertex",
        "exit_vertex", "other_vertex", "current_n_raw",
    ]:
        t[c] = pd.to_numeric(t[c], errors="raise").astype(np.int64)
    t["current_residence_ps"] = pd.to_numeric(
        t["current_residence_ps"], errors="raise"
    ).astype(float)
    t["pair_fate"] = t["pair_fate"].astype(str)

    eidx = e.set_index("episode_id", drop=False)
    sidx = s4.set_index("event_id", drop=False)
    missing_ep = sorted(set(t["current_episode_id"]) - set(eidx.index))
    if missing_ep:
        raise RuntimeError(f"{system}: missing central episodes, first={missing_ep[:5]}")

    rows: List[Dict[str, object]] = []
    diag = defaultdict(int)
    for mechanism_event_id, r in enumerate(t.itertuples(index=False)):
        cur = eidx.loc[int(r.current_episode_id)]
        entry_id = int(cur.entry_event_id)
        exit_id = int(cur.exit_event_id)
        if entry_id not in sidx.index or exit_id not in sidx.index:
            diag["missing_stage4_event"] += 1
            continue
        ent = sidx.loc[entry_id]
        esc = sidx.loc[exit_id]

        prev_edge = (int(r.prev_edge_lo), int(r.prev_edge_hi))
        curr_edge = (int(r.current_edge_lo), int(r.current_edge_hi))
        next_edge = (int(r.next_edge_lo), int(r.next_edge_hi))
        previous_outside = _one_outside(prev_edge, curr_edge, "previous edge")
        next_outside = _one_outside(next_edge, curr_edge, "next edge")
        escape_carrier = int(r.exit_vertex)
        pair_mate = _one_outside(curr_edge, (escape_carrier,), "current pair")
        entry_side = int(escape_carrier == int(r.entry_vertex))
        observed_exact = int(str(r.pair_fate) == "exact_return")

        diag["entry_event_topology_mismatch"] += int(
            int(ent.A_old_O) != int(r.entry_vertex)
            or int(ent.B_new_O) != int(r.other_vertex)
        )
        diag["escape_event_topology_mismatch"] += int(
            int(esc.A_old_O) != escape_carrier
            or int(esc.B_new_O) != next_outside
        )
        diag["episode_event_mismatch"] += int(
            int(cur.entry_frame) != int(ent.frame)
            or int(cur.exit_frame) != int(esc.frame)
            or int(cur.exit_old_site) != int(esc.A_old_O)
            or int(cur.exit_new_site) != int(esc.B_new_O)
        )
        diag["walker_mismatch"] += int(
            int(r.walker) != int(cur.walker)
            or int(r.walker) != int(ent.walker)
            or int(r.walker) != int(esc.walker)
        )
        diag["block_mismatch"] += int(
            int(r.block) != int(ent.block) or int(r.block) != int(esc.block)
        )
        diag["fate_side_mismatch"] += int(
            entry_side != int(str(r.pair_fate) in {"branch_back", "exact_return"})
        )
        # Exact return is equality of the *unordered edges*, not merely reuse
        # of the preceding outside oxygen.  The latter can also occur for the
        # triangular onward path {X,A}->{A,B}->{B,X}; it is not a return to
        # {X,A}.  Because the Stage-7c edge columns are canonical (lo, hi),
        # tuple equality is the locked upstream definition.
        diag["exact_edge_mismatch"] += int(
            observed_exact != int(next_edge == prev_edge)
        )
        diag["exact_vertex_identity_mismatch"] += int(
            observed_exact
            != int(entry_side and next_outside == previous_outside)
        )

        rows.append({
            "mechanism_event_id": int(mechanism_event_id),
            "system": system,
            "c_M": float(r.c_M),
            "walker": int(r.walker),
            "block": int(r.block),
            "prev_episode_id": int(r.prev_episode_id),
            "current_episode_id": int(r.current_episode_id),
            "next_episode_id": int(r.next_episode_id),
            "pair_fate": str(r.pair_fate),
            "observed_exact": observed_exact,
            "entry_side_escape": entry_side,
            "entry_vertex_O": int(r.entry_vertex),
            "other_vertex_O": int(r.other_vertex),
            "escape_carrier_O": escape_carrier,
            "pair_mate_at_escape_O": pair_mate,
            "previous_outside_O": previous_outside,
            "actual_exit_target_O": next_outside,
            "current_n_raw": int(r.current_n_raw),
            "current_residence_ps": float(r.current_residence_ps),
            "central_entry_event_id": entry_id,
            "central_exit_event_id": exit_id,
            "pair_entry_frame": int(ent.frame),
            "escape_event_frame": int(esc.frame),
            "escape_pre_frame": int(esc.pre_frame),
            "stage4_escape_nacc": float(esc.nacc_A_pre),
            "stage4_actual_target_hbond": int(esc.B_to_A_is_hbond_pre),
            "stage4_actual_target_distance_A": float(esc.d_AB_pre_A),
            "stage4_actual_target_angle_deg": float(esc.B_to_A_angle_deg_pre),
        })

    out = pd.DataFrame(rows)
    diag["n_transition_rows"] = int(len(t))
    diag["n_joined_rows"] = int(len(out))
    diag["invalid_fate_rows"] = int(np.sum(~t["pair_fate"].isin(FATES)))
    return out, dict(diag)


def angle_oho(donor_o: np.ndarray, h: np.ndarray,
              acceptor_o: np.ndarray, box: float) -> float:
    v1 = D.mic(np.asarray(donor_o) - np.asarray(h), box)
    v2 = D.mic(np.asarray(acceptor_o) - np.asarray(h), box)
    n1, n2 = float(np.linalg.norm(v1)), float(np.linalg.norm(v2))
    if n1 < 1e-12 or n2 < 1e-12:
        return float("nan")
    c = float(np.dot(v1, v2) / (n1 * n2))
    return float(math.degrees(math.acos(max(-1.0, min(1.0, c)))))


class FrameAnalyzer:
    """Geometry and identity cache for one saved frame."""

    def __init__(self, Opos: np.ndarray, Hpos: np.ndarray, Kpos: np.ndarray,
                 box: float, n_oh: int, cfg: Mapping[str, object]):
        self.O = np.asarray(Opos, dtype=float)
        self.H = np.asarray(Hpos, dtype=float)
        self.K = np.asarray(Kpos, dtype=float)
        self.box = float(box)
        self.cfg = cfg
        self.oh_mask, self.h_to_o, self.counts, self.fallback = D.assign_hydroxide(
            self.O, self.H, self.box, int(n_oh)
        )
        self.owner_h: Dict[int, np.ndarray] = {}
        for o in range(len(self.O)):
            self.owner_h[o] = np.where(self.h_to_o == o)[0].astype(int)
        self.water_o = np.where(self.counts == 2)[0].astype(int)
        self._site_cache: Dict[int, Dict[str, float]] = {}
        self._donor_cache: Dict[Tuple[int, float, float], np.ndarray] = {}

    def distance(self, i: int, j: int) -> float:
        return float(np.linalg.norm(D.mic(self.O[int(j)] - self.O[int(i)], self.box)))

    def best_angle(self, donor: int, acceptor: int) -> float:
        hs = self.owner_h.get(int(donor), np.empty(0, dtype=int))
        if len(hs) == 0:
            return float("nan")
        values = [angle_oho(self.O[int(donor)], self.H[h],
                            self.O[int(acceptor)], self.box) for h in hs]
        finite = [x for x in values if np.isfinite(x)]
        return float(max(finite)) if finite else float("nan")

    def donor_oxygens_to(self, acceptor: int, rcut: float,
                         angle_cut: float) -> np.ndarray:
        key = (int(acceptor), float(rcut), float(angle_cut))
        if key in self._donor_cache:
            return self._donor_cache[key]
        out: List[int] = []
        for donor in self.water_o:
            donor = int(donor)
            if donor == int(acceptor):
                continue
            if self.distance(donor, int(acceptor)) >= float(rcut):
                continue
            a = self.best_angle(donor, int(acceptor))
            if np.isfinite(a) and a > float(angle_cut):
                out.append(donor)
        arr = np.asarray(sorted(set(out)), dtype=int)
        self._donor_cache[key] = arr
        return arr

    def distance_candidates(self, acceptor: int, rcut: float) -> np.ndarray:
        out = [int(o) for o in self.water_o
               if int(o) != int(acceptor)
               and self.distance(int(o), int(acceptor)) < float(rcut)]
        return np.asarray(sorted(set(out)), dtype=int)

    def donated_acceptors(self, donor: int, rcut: float,
                          angle_cut: float) -> np.ndarray:
        out: List[int] = []
        for acceptor in range(len(self.O)):
            if acceptor == int(donor):
                continue
            if self.distance(int(donor), acceptor) >= float(rcut):
                continue
            a = self.best_angle(int(donor), acceptor)
            if np.isfinite(a) and a > float(angle_cut):
                out.append(int(acceptor))
        return np.asarray(sorted(set(out)), dtype=int)

    def k_contact_set(self, site: int) -> np.ndarray:
        if len(self.K) == 0:
            return np.empty(0, dtype=int)
        d = np.linalg.norm(D.mic(self.K - self.O[int(site)], self.box), axis=1)
        return np.where(d < float(self.cfg["k_contact_cut_A"]))[0].astype(int)

    def site(self, site: int) -> Dict[str, float]:
        site = int(site)
        if site in self._site_cache:
            return self._site_cache[site]
        rcut = float(self.cfg["hb_oo_cut_A"])
        acut = float(self.cfg["hb_angle_cut_deg"])
        donors = self.donor_oxygens_to(site, rcut, acut)
        donated = self.donated_acceptors(site, rcut, acut)
        kc = self.k_contact_set(site)
        if len(self.K):
            kd = np.linalg.norm(D.mic(self.K - self.O[site], self.box), axis=1)
            min_k = float(np.min(kd))
        else:
            min_k = float("nan")
        dO = np.linalg.norm(D.mic(self.O - self.O[site], self.box), axis=1)
        shell = (dO < float(self.cfg["local_shell_cut_A"])) & (np.arange(len(self.O)) != site)
        rec = {
            "h_count": int(self.counts[site]),
            "is_hydroxide": int(self.oh_mask[site]),
            "nacc_unique": int(len(donors)),
            "nacc_hydrogen_count": int(D.hbond_mask(
                self.O, self.H, self.h_to_o, self.counts, site, self.box,
                rcut, acut
            )),
            "ndon_unique": int(len(donated)),
            "nK_contact": int(len(kc)),
            "min_K_A": min_k,
            "nwater_local": int(np.sum(shell & (self.counts == 2))),
            "nOH_local": int(np.sum(shell & self.oh_mask)),
        }
        self._site_cache[site] = rec
        return rec

    def link(self, donor: int, acceptor: int) -> Dict[str, float]:
        d = self.distance(int(donor), int(acceptor))
        a = self.best_angle(int(donor), int(acceptor))
        eligible = int(
            int(self.counts[int(donor)]) == 2
            and d < float(self.cfg["hb_oo_cut_A"])
            and np.isfinite(a)
            and a > float(self.cfg["hb_angle_cut_deg"])
        )
        return {"distance_A": d, "angle_deg": a, "hbond": eligible,
                "donor_is_water": int(self.counts[int(donor)] == 2)}

    def k_bridge(self, a: int, b: int) -> int:
        return int(len(set(self.k_contact_set(int(a))).intersection(
            set(self.k_contact_set(int(b)))
        )))


def _prefixed(prefix: str, values: Mapping[str, object]) -> Dict[str, object]:
    return {f"{prefix}{k}": v for k, v in values.items()}


def null_probability(entry_side: int, previous_eligible: int,
                     n_candidates: int, target_valid: int) -> float:
    """Topology-aware eventwise exact-return probability under uniform choice."""
    if not int(target_valid) or int(n_candidates) <= 0:
        return float("nan")
    return float(int(entry_side) * int(previous_eligible) / int(n_candidates))


def pair_entry_descriptors(row, fa: FrameAnalyzer) -> Dict[str, object]:
    defect = int(row.other_vertex_O)  # entry event A(entry)->B(other), post frame
    entry = int(row.entry_vertex_O)
    previous = int(row.previous_outside_O)
    rec: Dict[str, object] = {
        "pair_entry_identity_fallback": int(fa.fallback),
        "pair_entry_expected_defect_is_OH": int(fa.oh_mask[defect]),
        "pair_entry_nK_bridge_entry_previous": fa.k_bridge(entry, previous),
    }
    rec.update(_prefixed("pair_entry_defect_", fa.site(defect)))
    rec.update(_prefixed("pair_entry_entry_vertex_", fa.site(entry)))
    rec.update(_prefixed("pair_entry_previous_vertex_", fa.site(previous)))
    rec.update(_prefixed("pair_entry_prev_to_entry_", fa.link(previous, entry)))
    return rec


def escape_descriptors(row, fa: FrameAnalyzer,
                       cfg: Mapping[str, object]) -> Dict[str, object]:
    carrier = int(row.escape_carrier_O)
    pair_mate = int(row.pair_mate_at_escape_O)
    entry = int(row.entry_vertex_O)
    previous = int(row.previous_outside_O)
    target = int(row.actual_exit_target_O)
    rcut = float(cfg["hb_oo_cut_A"])
    acut = float(cfg["hb_angle_cut_deg"])

    hb_all = set(map(int, fa.donor_oxygens_to(carrier, rcut, acut)))
    dist_all = set(map(int, fa.distance_candidates(
        carrier, float(cfg["distance_candidate_cut_A"])
    )))
    hb = hb_all - {pair_mate, carrier}
    dist = dist_all - {pair_mate, carrier}
    prev_hb = int(previous in hb)
    prev_dist = int(previous in dist)
    target_hb = int(target in hb)
    target_dist = int(target in dist)

    rec: Dict[str, object] = {
        "escape_identity_fallback": int(fa.fallback),
        "escape_expected_carrier_is_OH": int(fa.oh_mask[carrier]),
        # Stage 4 defines the transfer target by defect identity: before the
        # transfer it must not be a hydroxide site.  Exact two-proton counting
        # is a stricter geometry-support condition and can fail in ambiguous
        # nearest-O frames; those events are excluded by target_valid and are
        # reported through candidate coverage rather than treated as corrupt.
        "escape_actual_target_is_nonhydroxide": int(not fa.oh_mask[target]),
        "escape_actual_target_is_water": int(fa.counts[target] == 2),
        "escape_n_candidates_hb": int(len(hb)),
        "escape_previous_eligible_hb": prev_hb,
        "escape_actual_target_eligible_hb": target_hb,
        "escape_null_valid_hb": int(target_hb and len(hb) > 0),
        "escape_p_exact_null_hb": null_probability(
            int(row.entry_side_escape), prev_hb, len(hb), target_hb
        ),
        "escape_p_exact_null_hb_given_entry": (
            float(prev_hb / len(hb))
            if int(row.entry_side_escape) and target_hb and len(hb) > 0
            else float("nan")
        ),
        "escape_n_alternatives_hb": int(len(hb) - prev_hb),
        "escape_n_candidates_distance": int(len(dist)),
        "escape_previous_eligible_distance": prev_dist,
        "escape_actual_target_eligible_distance": target_dist,
        "escape_null_valid_distance": int(target_dist and len(dist) > 0),
        "escape_p_exact_null_distance": null_probability(
            int(row.entry_side_escape), prev_dist, len(dist), target_dist
        ),
        "escape_p_exact_null_distance_given_entry": (
            float(prev_dist / len(dist))
            if int(row.entry_side_escape) and target_dist and len(dist) > 0
            else float("nan")
        ),
        "escape_n_alternatives_distance": int(len(dist) - prev_dist),
        "escape_nK_bridge_entry_previous": fa.k_bridge(entry, previous),
        "escape_nK_bridge_current_pair": fa.k_bridge(carrier, pair_mate),
    }
    rec.update(_prefixed("escape_defect_", fa.site(carrier)))
    rec.update(_prefixed("escape_entry_vertex_", fa.site(entry)))
    rec.update(_prefixed("escape_previous_vertex_", fa.site(previous)))
    rec.update(_prefixed("escape_pair_mate_", fa.site(pair_mate)))
    rec.update(_prefixed("escape_actual_target_", fa.link(target, carrier)))
    rec.update(_prefixed("escape_previous_to_carrier_", fa.link(previous, carrier)))
    rec.update(_prefixed("escape_prev_to_entry_", fa.link(previous, entry)))
    rec.update(_prefixed("escape_pairmate_to_carrier_", fa.link(pair_mate, carrier)))

    rgrid = [float(x) for x in cfg["null_sensitivity"]["oo_cut_A"]]
    agrid = [float(x) for x in cfg["null_sensitivity"]["angle_cut_deg"]]
    for r in rgrid:
        for a in agrid:
            tag = f"r{r:g}_a{a:g}".replace(".", "p")
            cand = set(map(int, fa.donor_oxygens_to(carrier, r, a))) - {
                pair_mate, carrier
            }
            prev_ok = int(previous in cand)
            target_ok = int(target in cand)
            rec[f"sens_{tag}_n"] = int(len(cand))
            rec[f"sens_{tag}_prev"] = prev_ok
            rec[f"sens_{tag}_target"] = target_ok
            rec[f"sens_{tag}_p"] = null_probability(
                int(row.entry_side_escape), prev_ok, len(cand), target_ok
            )
    return rec


def replay_target_frames(system: str, xyz: Path, events: pd.DataFrame,
                         cfg: Mapping[str, object], progress: int,
                         max_frames: int | None) -> Tuple[pd.DataFrame, Dict[str, object]]:
    meta = D.system_meta(system)
    box = float(meta["box"])
    n_oh = int(meta["n_OH"])
    n_atoms = int(meta["n_atoms"])

    requests: Dict[int, List[Tuple[int, str]]] = defaultdict(list)
    for i, r in events.iterrows():
        requests[int(r["pair_entry_frame"])].append((int(i), "entry"))
        requests[int(r["escape_pre_frame"])].append((int(i), "escape"))
    if not requests:
        raise RuntimeError(f"{system}: no target frames")
    last_target = max(requests)
    if max_frames is not None:
        last_target = min(last_target, int(max_frames) - 1)

    descriptors: List[Dict[str, object]] = [dict() for _ in range(len(events))]
    O_idx = H_idx = K_idx = None
    n_target_frames = 0
    n_fallback_target_frames = 0
    n_requests = 0
    last_seen = -1

    for frame, symbols, coords in D.iter_xyz(xyz, n_atoms, True, max_frames):
        last_seen = int(frame)
        if O_idx is None:
            if symbols is None:
                raise RuntimeError(f"{system}: first trajectory frame lacks symbols")
            O_idx, H_idx, K_idx = D.species_indices(symbols)
        if frame in requests:
            fa = FrameAnalyzer(coords[O_idx], coords[H_idx], coords[K_idx],
                               box, n_oh, cfg)
            n_target_frames += 1
            n_fallback_target_frames += int(fa.fallback)
            for idx, kind in requests[frame]:
                row = events.iloc[idx]
                values = (pair_entry_descriptors(row, fa) if kind == "entry"
                          else escape_descriptors(row, fa, cfg))
                overlap = set(descriptors[idx]).intersection(values)
                if overlap:
                    raise RuntimeError(
                        f"{system}: duplicate descriptor keys for event {idx}: {overlap}"
                    )
                descriptors[idx].update(values)
                n_requests += 1
        if progress and (frame + 1) % int(progress) == 0:
            print(f"  {system}: streamed {frame+1:,} frames; "
                  f"target frames {n_target_frames:,}", flush=True)
        if frame >= last_target:
            break

    missing = [i for i, x in enumerate(descriptors)
               if "pair_entry_defect_nacc_unique" not in x
               or "escape_defect_nacc_unique" not in x]
    if missing:
        raise RuntimeError(
            f"{system}: {len(missing)} events lack entry/escape geometry; "
            f"last trajectory frame read={last_seen}, first missing={missing[:5]}"
        )

    out = pd.concat([events.reset_index(drop=True), pd.DataFrame(descriptors)], axis=1)
    for stem in ["nacc_unique", "ndon_unique", "nK_contact"]:
        out[f"delta_defect_{stem}"] = (
            out[f"escape_defect_{stem}"] - out[f"pair_entry_defect_{stem}"]
        )
    out["delta_entry_vertex_nK_contact"] = (
        out["escape_entry_vertex_nK_contact"]
        - out["pair_entry_entry_vertex_nK_contact"]
    )
    out["prev_entry_hbond_persisted"] = (
        out["pair_entry_prev_to_entry_hbond"].astype(int)
        * out["escape_prev_to_entry_hbond"].astype(int)
    )
    stream_diag = {
        "n_target_frames": int(n_target_frames),
        "n_fallback_target_frames": int(n_fallback_target_frames),
        "target_frame_fallback_fraction": float(
            n_fallback_target_frames / max(n_target_frames, 1)
        ),
        "n_frame_requests": int(n_requests),
        "expected_frame_requests": int(2 * len(events)),
        "last_target_frame": int(max(requests)),
        "last_trajectory_frame_read": int(last_seen),
    }
    return out, stream_diag


def make_block_tables(events: pd.DataFrame, cfg: Mapping[str, object],
                      descriptor_spec: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    null_rows: List[Dict[str, object]] = []
    pathway_rows: List[Dict[str, object]] = []
    structure_rows: List[Dict[str, object]] = []
    sensitivity_rows: List[Dict[str, object]] = []

    models = {
        "hbond": {
            "valid": "escape_null_valid_hb",
            "p": "escape_p_exact_null_hb",
            "p_entry": "escape_p_exact_null_hb_given_entry",
            "n": "escape_n_candidates_hb",
            "prev": "escape_previous_eligible_hb",
        },
        "distance": {
            "valid": "escape_null_valid_distance",
            "p": "escape_p_exact_null_distance",
            "p_entry": "escape_p_exact_null_distance_given_entry",
            "n": "escape_n_candidates_distance",
            "prev": "escape_previous_eligible_distance",
        },
    }

    for block, g in events.groupby("block", sort=True):
        n = int(len(g))
        counts = g["pair_fate"].value_counts()
        prec = {
            "system": str(g["system"].iloc[0]), "c_M": float(g["c_M"].iloc[0]),
            "block": int(block), "n_transition_events": n,
        }
        for fate in FATES:
            prec[f"n_{fate}"] = int(counts.get(fate, 0))
            prec[f"P_{fate}"] = float(counts.get(fate, 0) / n)
        prec["probability_closure"] = float(sum(prec[f"P_{f}"] for f in FATES))
        prec["P_entry_side"] = float(g["entry_side_escape"].mean())
        pathway_rows.append(prec)

        for model, col in models.items():
            valid = g[col["valid"]].astype(int) == 1
            v = g.loc[valid]
            ent = v[v["entry_side_escape"].astype(int) == 1]
            p_obs = float(v["observed_exact"].mean()) if len(v) else np.nan
            p_null = float(v[col["p"]].mean()) if len(v) else np.nan
            p_obs_ent = float(ent["observed_exact"].mean()) if len(ent) else np.nan
            p_null_ent = float(ent[col["p_entry"]].mean()) if len(ent) else np.nan
            n_by_fate = {
                fate: int(np.sum(g["pair_fate"].astype(str) == fate)) for fate in FATES
            }
            nv_by_fate = {
                fate: int(np.sum(v["pair_fate"].astype(str) == fate)) for fate in FATES
            }
            null_rows.append({
                "system": str(g["system"].iloc[0]),
                "c_M": float(g["c_M"].iloc[0]),
                "block": int(block),
                "null_model": model,
                "n_events_full": n,
                "n_events_valid": int(len(v)),
                "target_coverage": float(len(v) / n),
                "P_exact_full": float(g["observed_exact"].mean()),
                "P_exact_obs_valid": p_obs,
                "P_exact_null": p_null,
                "Delta_P_exact": p_obs - p_null,
                "E_exact": p_obs / p_null if np.isfinite(p_null) and p_null > 0 else np.nan,
                "n_entry_side_valid": int(len(ent)),
                "P_exact_given_entry_obs": p_obs_ent,
                "P_exact_given_entry_null": p_null_ent,
                "Delta_P_exact_given_entry": p_obs_ent - p_null_ent,
                "E_exact_given_entry": (
                    p_obs_ent / p_null_ent
                    if np.isfinite(p_null_ent) and p_null_ent > 0 else np.nan
                ),
                "mean_n_candidates": float(v[col["n"]].mean()) if len(v) else np.nan,
                "P_previous_eligible": float(v[col["prev"]].mean()) if len(v) else np.nan,
                **{f"n_{fate}_full": n_by_fate[fate] for fate in FATES},
                **{f"n_{fate}_valid": nv_by_fate[fate] for fate in FATES},
                **{
                    f"target_coverage_{fate}": (
                        float(nv_by_fate[fate] / n_by_fate[fate])
                        if n_by_fate[fate] else np.nan
                    ) for fate in FATES
                },
            })

        for fate in FATES:
            h = g[g["pair_fate"] == fate]
            for descriptor in descriptor_spec["descriptor"].astype(str):
                values = pd.to_numeric(h[descriptor], errors="coerce").dropna()
                structure_rows.append({
                    "system": str(g["system"].iloc[0]),
                    "c_M": float(g["c_M"].iloc[0]),
                    "block": int(block),
                    "pair_fate": fate,
                    "descriptor": descriptor,
                    "n_events": int(len(values)),
                    "mean": float(values.mean()) if len(values) else np.nan,
                    "sd_events": float(values.std(ddof=1)) if len(values) > 1 else np.nan,
                })

        rgrid = [float(x) for x in cfg["null_sensitivity"]["oo_cut_A"]]
        agrid = [float(x) for x in cfg["null_sensitivity"]["angle_cut_deg"]]
        for r in rgrid:
            for a in agrid:
                tag = f"r{r:g}_a{a:g}".replace(".", "p")
                valid = g[f"sens_{tag}_target"].astype(int) == 1
                v = g.loc[valid]
                po = float(v["observed_exact"].mean()) if len(v) else np.nan
                pn = float(v[f"sens_{tag}_p"].mean()) if len(v) else np.nan
                sensitivity_rows.append({
                    "system": str(g["system"].iloc[0]),
                    "c_M": float(g["c_M"].iloc[0]),
                    "block": int(block),
                    "oo_cut_A": r,
                    "angle_cut_deg": a,
                    "n_events_full": n,
                    "n_events_valid": int(len(v)),
                    "target_coverage": float(len(v) / n),
                    "P_exact_obs_valid": po,
                    "P_exact_null": pn,
                    "Delta_P_exact": po - pn,
                    "E_exact": po / pn if np.isfinite(pn) and pn > 0 else np.nan,
                    "mean_n_candidates": (
                        float(v[f"sens_{tag}_n"].mean()) if len(v) else np.nan
                    ),
                })

    return {
        "null_blocks": pd.DataFrame(null_rows),
        "pathway_blocks": pd.DataFrame(pathway_rows),
        "structure_blocks": pd.DataFrame(structure_rows),
        "null_sensitivity_blocks": pd.DataFrame(sensitivity_rows),
    }


def diagnostics(events: pd.DataFrame, topology: Mapping[str, int],
                stream: Mapping[str, object], cfg: Mapping[str, object]) -> Dict[str, object]:
    result: Dict[str, object] = {
        "stage": STAGE, "version": VERSION, "system": str(events["system"].iloc[0]),
        "n_events": int(len(events)), **dict(topology), **dict(stream),
    }
    result.update({
        "duplicate_mechanism_event_id": int(events["mechanism_event_id"].duplicated().sum()),
        "invalid_fate_after_join": int(np.sum(~events["pair_fate"].isin(FATES))),
        "pathway_side_mismatch_after_geometry": int(np.sum(
            events["entry_side_escape"].astype(int)
            != events["pair_fate"].isin(["branch_back", "exact_return"]).astype(int)
        )),
        "exact_vertex_identity_mismatch_after_geometry": int(np.sum(
            events["observed_exact"].astype(int)
            != (
                events["entry_side_escape"].astype(int)
                * (events["actual_exit_target_O"].astype(int)
                   == events["previous_outside_O"].astype(int)).astype(int)
            )
        )),
        "entry_defect_identity_mismatch": int(np.sum(
            events["pair_entry_expected_defect_is_OH"].astype(int) != 1
        )),
        "escape_carrier_identity_mismatch": int(np.sum(
            events["escape_expected_carrier_is_OH"].astype(int) != 1
        )),
        "escape_target_hard_count_not_two": int(np.sum(
            events["escape_actual_target_is_water"].astype(int) != 1
        )),
        "escape_target_is_hydroxide": int(np.sum(
            events["escape_actual_target_is_nonhydroxide"].astype(int) != 1
        )),
        "hbond_candidate_not_subset_distance": int(np.sum(
            events["escape_n_candidates_hb"].astype(int)
            > events["escape_n_candidates_distance"].astype(int)
        )),
        "primary_target_coverage": float(events["escape_null_valid_hb"].mean()),
        "distance_target_coverage": float(events["escape_null_valid_distance"].mean()),
        "max_abs_stage4_target_distance_diff_A": float(np.nanmax(np.abs(
            events["stage4_actual_target_distance_A"].to_numpy(float)
            - events["escape_actual_target_distance_A"].to_numpy(float)
        ))),
        # Stage 4's transfer-geometry field follows the hydrogen that actually
        # changes owner.  The candidate-set definition intentionally uses the
        # best donor H on each water, as in Stage 4's donors_to() network
        # descriptor.  Their angles/H-bond flags are therefore audit contrasts,
        # not expected arithmetic identities.
        "max_abs_stage4_transferH_vs_candidate_angle_diff_deg": float(np.nanmax(np.abs(
            events["stage4_actual_target_angle_deg"].to_numpy(float)
            - events["escape_actual_target_angle_deg"].to_numpy(float)
        ))),
        "stage4_transferH_vs_candidate_hbond_disagreements": int(np.sum(
            events["stage4_actual_target_hbond"].astype(int)
            != events["escape_actual_target_hbond"].astype(int)
        )),
    })
    fatal_zero = [
        "missing_stage4_event", "entry_event_topology_mismatch",
        "escape_event_topology_mismatch", "episode_event_mismatch",
        "walker_mismatch", "block_mismatch", "fate_side_mismatch",
        "exact_edge_mismatch", "exact_vertex_identity_mismatch",
        "invalid_fate_rows",
        "duplicate_mechanism_event_id", "invalid_fate_after_join",
        "pathway_side_mismatch_after_geometry",
        "exact_vertex_identity_mismatch_after_geometry",
        "entry_defect_identity_mismatch", "escape_carrier_identity_mismatch",
        "escape_target_is_hydroxide", "hbond_candidate_not_subset_distance",
    ]
    failed = [k for k in fatal_zero if int(result.get(k, 0)) != 0]
    if int(result["n_joined_rows"]) != int(result["n_transition_rows"]):
        failed.append("transition_join_accounting")
    if int(result["n_frame_requests"]) != int(result["expected_frame_requests"]):
        failed.append("frame_request_accounting")
    if float(result["max_abs_stage4_target_distance_diff_A"]) > 1e-10:
        failed.append("stage4_distance_closure")
    result["computational_status"] = "PASS" if not failed else "FAIL"
    result["failed_checks"] = ";".join(failed)
    gate = float(cfg["primary_target_coverage_gate"])
    result["primary_null_status"] = (
        "PASS" if float(result["primary_target_coverage"]) >= gate else "WARN"
    )
    result["primary_target_coverage_gate"] = gate
    return result


def stage4_event_path(base: Path, system: str) -> Path:
    for name in ["stage4_events.csv.gz", f"stage4_events_{system}.csv.gz",
                 "stage4_events.csv", f"stage4_events_{system}.csv"]:
        p = base / system / name
        if p.exists():
            return p
    raise FileNotFoundError(f"No Stage4 event catalogue under {base/system}")


def analyse_system(system: str, root: Path, trajectory_name: str,
                   stage4_dir: Path, stage7_dir: Path, stage7c_dir: Path,
                   outdir: Path, cfg: Mapping[str, object], config_path: Path,
                   descriptor_spec_path: Path, progress: int,
                   max_frames: int | None) -> None:
    meta = D.system_meta(system)
    xyz = root / system / trajectory_name
    transitions_path = stage7c_dir / system / "stage7c_transition_events.csv.gz"
    episodes_path = stage7_dir / system / "stage7_pair_episodes.csv.gz"
    s4path = stage4_event_path(stage4_dir, system)
    for p in [xyz, transitions_path, episodes_path, s4path, descriptor_spec_path]:
        if not p.exists():
            raise FileNotFoundError(p)

    print("\n" + "=" * 100)
    print(f"P2M MEMORY MECHANISM | {system} | c={meta['c_M']:g} M")
    print(f"  trajectory : {xyz}")
    print(f"  pair fates : {transitions_path}")
    print("  frames      : pair-entry post frame + pair-escape pre frame")
    print("=" * 100, flush=True)

    skeleton, topology_diag = build_event_skeleton(
        system, transitions_path, episodes_path, s4path
    )
    events, stream_diag = replay_target_frames(
        system, xyz, skeleton, cfg, progress, max_frames
    )
    spec = pd.read_csv(descriptor_spec_path)
    missing_desc = [x for x in spec["descriptor"].astype(str) if x not in events.columns]
    if missing_desc:
        raise RuntimeError(f"Descriptor specification refers to missing columns: {missing_desc}")
    tables = make_block_tables(events, cfg, spec)
    diag = diagnostics(events, topology_diag, stream_diag, cfg)
    if diag["computational_status"] != "PASS":
        raise RuntimeError(f"{system}: invariant failure(s): {diag['failed_checks']}")

    sd = outdir / system
    sd.mkdir(parents=True, exist_ok=True)
    events.to_csv(sd / "P2M_escape_events.csv.gz", index=False, compression="gzip")
    for name, table in tables.items():
        table.to_csv(sd / f"P2M_{name}.csv", index=False)
    pd.DataFrame([diag]).to_csv(sd / "P2M_diagnostics.csv", index=False)
    provenance = {
        "stage": STAGE, "version": VERSION, "system": system,
        "definitions_version": D.__version__,
        "definitions_path": str(Path(__file__).resolve().parents[1] / "koh_events" / "definitions.py"),
        "configuration": dict(cfg), "configuration_sha256": sha256(config_path),
        "descriptor_spec_sha256": sha256(descriptor_spec_path),
        "trajectory": str(xyz), "stage4_events": str(s4path),
        "stage7_episodes": str(episodes_path),
        "stage7c_transitions": str(transitions_path),
        "frame_convention": {
            "pair_entry": "central entry-event post frame",
            "pair_escape": "outgoing edge-renewal pre frame",
        },
        "null_definition": (
            "uniform among eligible outside-pair water-donor oxygens; zero exact-return "
            "probability unless escape carrier is the entry vertex"
        ),
        "statistics": "complete 1 ns Stage7c blocks; block-first reduction",
    }
    (sd / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")

    print(f"  transition events       : {len(events):,}")
    print(f"  H-bond target coverage  : {diag['primary_target_coverage']:.4f}")
    print(f"  distance target coverage: {diag['distance_target_coverage']:.4f}")
    print(f"  primary null status     : {diag['primary_null_status']}")
    print(f"  output                  : {sd}")


def build_parser() -> argparse.ArgumentParser:
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(
        description="Paper-2 exact-return availability null and structural mechanism",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("--root", type=Path, default=PROJECT)
    ap.add_argument("--trajectory-name", default="md_trajectory.xyz")
    ap.add_argument("--stage4-dir", type=Path,
                    default=PROJECT / "results/tables/stage4_relay/canonical")
    ap.add_argument("--stage7-dir", type=Path,
                    default=PROJECT / "results/tables/stage7_dimer/canonical")
    ap.add_argument("--stage7c-dir", type=Path,
                    default=PROJECT / "results/tables/stage7_dimer/canonical/stage7c")
    ap.add_argument("--outdir", type=Path,
                    default=PROJECT / "results/pipeline2/P2_memory_mechanism/canonical")
    ap.add_argument("--config", type=Path, default=here / "P2M_config.json")
    ap.add_argument("--descriptor-spec", type=Path,
                    default=here / "P2M_DESCRIPTOR_SPEC_v0.1.csv")
    ap.add_argument("--systems", nargs="+", default=D.SYSTEM_ORDER)
    ap.add_argument("--progress", type=int, default=200000)
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--show-config", action="store_true")
    return ap


def main() -> None:
    args = build_parser().parse_args()
    cfg = load_config(args.config)
    if args.show_config:
        print(json.dumps({
            "stage": STAGE, "version": VERSION,
            "project": str(PROJECT), "definitions_version": D.__version__,
            "config": cfg,
        }, indent=2))
        return
    for system in args.systems:
        analyse_system(
            system=system,
            root=args.root.resolve(),
            trajectory_name=args.trajectory_name,
            stage4_dir=args.stage4_dir.resolve(),
            stage7_dir=args.stage7_dir.resolve(),
            stage7c_dir=args.stage7c_dir.resolve(),
            outdir=args.outdir.resolve(),
            cfg=cfg,
            config_path=args.config.resolve(),
            descriptor_spec_path=args.descriptor_spec.resolve(),
            progress=int(args.progress),
            max_frames=args.max_frames,
        )


if __name__ == "__main__":
    main()
