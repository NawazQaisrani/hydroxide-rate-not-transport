#!/usr/bin/env python3
"""
stage4_relay.py — STAGE 4: relay and network-memory analysis.

Stage 4 uses the locked Stage 3 compressed event catalogue as the sole event
source. It does not redetect or rematch hydroxide identity changes. The
trajectory is streamed only to evaluate relay geometry and jump directions for
the exact Stage 3 events.

For a transfer A -> B detected between saved frames t-1 and t:

* all relay descriptors are evaluated at t-1, where A is hydroxide and B is the
  donating water;
* a relay candidate C must donate a hydrogen bond to B using the same O-O and
  O-H...O criteria as Stage 0;
* C is classified forward/side/backward relative to the A->B axis;
* the next-event direction is the next jump of the same continuous walker;
* the 1 ps walker-resolved fate is read directly from Stage 3.

Outputs per system
------------------
stage4_blocks.csv          one record per physical block and conditioning state
stage4_diagnostics.csv     event-source, geometry and fingerprint checks
stage4_events.csv.gz       event-level relay catalogue keyed by Stage 3 event_id
provenance.json            source/configuration provenance

The canonical run requires the Stage 3 event catalogue and writes the Stage 4
catalogue for later joint analysis.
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
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import definitions as D  # noqa: E402

STAGE = "stage4_relay"
STAGE_VERSION = "1.0.1-candidate"
SOURCE_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
FATES = ("backhop", "single", "forward")
DEFAULT_CONE_COS = 0.5
DEFAULT_ION_FRACTION_CUT = 0.30


# =============================================================================
# Stage-specific configuration
# =============================================================================


def _clean_float(x: float) -> str:
    return f"{float(x):g}".replace("-", "m").replace(".", "p")


def params_digest(prm: D.Params) -> str:
    # Stable SHA256 digest of the Stage 0 parameter mapping.
    # Stage 0 v1.1.0 guarantees Params.to_dict(), but not Params.digest().
    payload = json.dumps(
        prm.to_dict(), sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    return hashlib.sha256(payload.encode()).hexdigest()


@dataclass(frozen=True)
class Stage4Config:
    cone_cos: float = DEFAULT_CONE_COS
    ion_fraction_cut: float = DEFAULT_ION_FRACTION_CUT

    def validate(self) -> None:
        if not (-1.0 < float(self.cone_cos) < 1.0):
            raise ValueError("--cone-cos must lie strictly between -1 and 1.")
        if not (0.0 <= float(self.ion_fraction_cut) <= 1.0):
            raise ValueError("--ion-fraction-cut must lie in [0, 1].")

    def to_dict(self) -> Dict[str, float]:
        return {
            "cone_cos": float(self.cone_cos),
            "ion_fraction_cut": float(self.ion_fraction_cut),
        }

    def digest(self) -> str:
        payload = json.dumps(self.to_dict(), sort_keys=True,
                             separators=(",", ":"), allow_nan=False)
        return hashlib.sha256(payload.encode()).hexdigest()

    def is_canonical(self) -> bool:
        return self == Stage4Config()

    def variant_tag(self, prm: D.Params) -> str:
        bits: List[str] = []
        if not prm.is_canonical():
            bits.append(prm.variant_tag())
        base = Stage4Config()
        if not np.isclose(self.cone_cos, base.cone_cos):
            bits.append(f"cone{_clean_float(self.cone_cos)}")
        if not np.isclose(self.ion_fraction_cut, base.ion_fraction_cut):
            bits.append(f"ionf{_clean_float(self.ion_fraction_cut)}")
        return "canonical" if not bits else "_".join(bits)


# =============================================================================
# Geometry helpers
# =============================================================================


def norm(v: np.ndarray) -> float:
    return float(np.linalg.norm(np.asarray(v, dtype=float)))


def norm_rows(a: np.ndarray) -> np.ndarray:
    return np.linalg.norm(np.asarray(a, dtype=float), axis=1)


def cos_between(v1: Optional[np.ndarray], v2: Optional[np.ndarray]) -> float:
    if v1 is None or v2 is None:
        return float("nan")
    n1, n2 = norm(v1), norm(v2)
    if n1 < 1e-12 or n2 < 1e-12:
        return float("nan")
    return float(np.dot(v1, v2) / (n1 * n2))


def classify_cone(value: float, cone_cos: float) -> str:
    if not np.isfinite(value):
        return "none"
    if value > cone_cos:
        return "forward"
    if value < -cone_cos:
        return "backward"
    return "side"


def angle_OHO(donor_o: np.ndarray, h: np.ndarray,
              acceptor_o: np.ndarray, box: float) -> float:
    v1 = D.mic(donor_o - h, box)
    v2 = D.mic(acceptor_o - h, box)
    n1, n2 = norm(v1), norm(v2)
    if n1 < 1e-12 or n2 < 1e-12:
        return float("nan")
    c = float(np.dot(v1, v2) / (n1 * n2))
    c = max(-1.0, min(1.0, c))
    return float(math.degrees(math.acos(c)))


def transfer_geometry(A: int, B: int,
                      prev_O: np.ndarray, prev_H: np.ndarray,
                      prev_h_to_o: np.ndarray, cur_h_to_o: np.ndarray,
                      box: float, prm: D.Params) -> Dict[str, object]:
    """Exact Stage 3 B-H...A geometry convention."""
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


def owner_hydrogens(h_to_o: np.ndarray) -> Dict[int, np.ndarray]:
    grouped: Dict[int, List[int]] = defaultdict(list)
    for h, owner in enumerate(h_to_o):
        grouped[int(owner)].append(int(h))
    return {owner: np.asarray(indices, dtype=int)
            for owner, indices in grouped.items()}


def donor_angle(donor_o: int, acceptor_o: int,
                Opos: np.ndarray, Hpos: np.ndarray,
                h_of_owner: Mapping[int, np.ndarray], box: float) -> float:
    hs = h_of_owner.get(int(donor_o), np.empty(0, dtype=int))
    if len(hs) == 0:
        return float("nan")
    angles = [angle_OHO(Opos[donor_o], Hpos[h], Opos[acceptor_o], box)
              for h in hs]
    finite = [x for x in angles if np.isfinite(x)]
    return max(finite) if finite else float("nan")


def donors_to(acceptor_o: int, candidates: np.ndarray,
              Opos: np.ndarray, Hpos: np.ndarray,
              h_of_owner: Mapping[int, np.ndarray], box: float,
              r_cut: float, angle_cut: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return donor O indices, O-O distances and best donor angles."""
    candidates = np.asarray(candidates, dtype=int)
    if len(candidates) == 0:
        return (np.empty(0, dtype=int), np.empty(0, dtype=float),
                np.empty(0, dtype=float))
    dr = D.mic(Opos[candidates] - Opos[int(acceptor_o)][None, :], box)
    distances = norm_rows(dr)
    near = np.where(
        (distances < float(r_cut)) & (candidates != int(acceptor_o))
    )[0]

    accepted: List[int] = []
    accepted_r: List[float] = []
    accepted_a: List[float] = []
    for j in near:
        donor = int(candidates[j])
        angle = donor_angle(
            donor, int(acceptor_o), Opos, Hpos, h_of_owner, box
        )
        if np.isfinite(angle) and angle > float(angle_cut):
            accepted.append(donor)
            accepted_r.append(float(distances[j]))
            accepted_a.append(float(angle))
    return (np.asarray(accepted, dtype=int),
            np.asarray(accepted_r, dtype=float),
            np.asarray(accepted_a, dtype=float))


def local_cage_around_B(A: int, B: int, Opos: np.ndarray,
                        Kpos: np.ndarray, h_counts: np.ndarray, box: float,
                        r_local: float) -> Dict[str, float]:
    """Background composition around B, excluding the reacting pair A-B.

    The old implementation counted A as a neighbouring hydroxide. Because A is
    the source defect and is necessarily adjacent to B, that made the ion
    crowding variable partly tautological. The primary fields below exclude A
    and B. ``local_n_OH_B_including_A`` is retained only as an audit diagnostic.
    """
    A, B = int(A), int(B)
    dO = norm_rows(D.mic(Opos - Opos[B], box))
    index = np.arange(len(Opos))
    neighbour_all = (dO < float(r_local)) & (index != B)
    neighbour_background = neighbour_all & (index != A)

    n_wat = int(np.sum((h_counts == 2) & neighbour_background))
    n_oh_background = int(np.sum((h_counts == 1) & neighbour_background))
    n_oh_including_A = int(np.sum((h_counts == 1) & neighbour_all))
    if len(Kpos):
        n_cat = int(np.sum(
            norm_rows(D.mic(Kpos - Opos[B], box)) < float(r_local)
        ))
    else:
        n_cat = 0
    total = n_wat + n_oh_background + n_cat
    f_wat = n_wat / total if total else np.nan
    f_cat = n_cat / total if total else np.nan
    f_oh = n_oh_background / total if total else np.nan
    return {
        "local_n_watO_B": float(n_wat),
        "local_n_cat_B": float(n_cat),
        "local_n_OH_B": float(n_oh_background),
        "local_n_OH_B_including_A": float(n_oh_including_A),
        "reactive_A_in_local_shell": int(dO[A] < float(r_local)),
        "local_f_wat_B": float(f_wat),
        "local_f_cat_B": float(f_cat),
        "local_f_OH_B": float(f_oh),
        "ion_crowding_B": float(f_cat + f_oh)
        if np.isfinite(f_cat) and np.isfinite(f_oh) else np.nan,
    }


def relay_metrics(A: int, B: int,
                  Opos: np.ndarray, Hpos: np.ndarray, Kpos: np.ndarray,
                  h_to_o: np.ndarray, h_counts: np.ndarray,
                  box: float, prm: D.Params,
                  cfg: Stage4Config) -> Dict[str, object]:
    """Relay descriptors on the pre-event frame."""
    A, B = int(A), int(B)
    h_of_owner = owner_hydrogens(h_to_o)

    AB = D.mic(Opos[B] - Opos[A], box)
    dAB = norm(AB)
    uAB = AB / dAB if dAB > 1e-12 else np.full(3, np.nan)

    water_os = np.where(h_counts == 2)[0]

    # Acceptor coordination of the old hydroxide A, for exact Stage 3 closure.
    nacc_A = int(D.hbond_mask(
        Opos, Hpos, h_to_o, h_counts, A, box,
        prm.hb_oo_cut, prm.hb_angle_cut
    ))

    donors_B, r_CB, angle_CB = donors_to(
        B, water_os, Opos, Hpos, h_of_owner, box,
        prm.hb_oo_cut, prm.hb_angle_cut
    )

    R_fwd = R_back = R_side = 0
    cosines: List[float] = []
    forward_candidates: List[Tuple[int, np.ndarray]] = []
    best_forward_cos = -np.inf
    best_forward_angle = np.nan
    best_forward_r = np.nan

    for idx, C in enumerate(donors_B):
        BC = D.mic(Opos[int(C)] - Opos[B], box)
        dBC = norm(BC)
        uBC = BC / dBC if dBC > 1e-12 else np.full(3, np.nan)
        c = float(np.dot(uAB, uBC)) if (
            np.all(np.isfinite(uAB)) and np.all(np.isfinite(uBC))
        ) else np.nan
        if np.isfinite(c):
            cosines.append(c)
        label = classify_cone(c, cfg.cone_cos)
        if label == "forward":
            R_fwd += 1
            forward_candidates.append((int(C), uBC))
            if c > best_forward_cos:
                best_forward_cos = c
                best_forward_angle = float(angle_CB[idx])
                best_forward_r = float(r_CB[idx])
        elif label == "backward":
            R_back += 1
        elif label == "side":
            R_side += 1

    # Count two-step donor paths D -> C -> B. This is a path count, not a
    # unique-water count; the binary availability is the primary statistic.
    R2_any = R2_local = R2_global = 0
    for C, uBC in forward_candidates:
        donors_C, _r2, _a2 = donors_to(
            C, water_os, Opos, Hpos, h_of_owner, box,
            prm.hb_oo_cut, prm.hb_angle_cut
        )
        for donor_D in donors_C:
            donor_D = int(donor_D)
            if donor_D == B:
                continue
            CD = D.mic(Opos[donor_D] - Opos[C], box)
            dCD = norm(CD)
            if dCD < 1e-12:
                continue
            uCD = CD / dCD
            R2_any += 1
            if np.all(np.isfinite(uBC)) and float(np.dot(uBC, uCD)) > cfg.cone_cos:
                R2_local += 1
            if np.all(np.isfinite(uAB)) and float(np.dot(uAB, uCD)) > cfg.cone_cos:
                R2_global += 1

    total_fb = R_fwd + R_back
    rec: Dict[str, object] = {
        "nacc_A_pre": nacc_A,
        "R_fwd_1": int(R_fwd),
        "R_back_1": int(R_back),
        "R_side_1": int(R_side),
        "R_total_1": int(len(donors_B)),
        "Delta_R_1": int(R_fwd - R_back),
        "Pi_R_1": (R_fwd - R_back) / total_fb if total_fb else np.nan,
        "mean_cos_C_to_B_vs_AB": float(np.mean(cosines)) if cosines else np.nan,
        "dead_end": int(R_fwd == 0),
        "relay_available": int(R_fwd >= 1),
        "relay_forward_biased": int(R_fwd > R_back),
        "relay_backward_biased": int(R_back > R_fwd),
        "relay_neutral_fb": int(R_back == R_fwd),
        "best_forward_cos_C": float(best_forward_cos)
        if np.isfinite(best_forward_cos) else np.nan,
        "best_forward_angle_CH_to_B_deg": float(best_forward_angle),
        "best_forward_r_CB_A": float(best_forward_r),
        "R_fwd_2_any": int(R2_any),
        "R_fwd_2_local": int(R2_local),
        "R_fwd_2_global": int(R2_global),
        "has_two_step_local": int(R2_local > 0),
        "has_two_step_global": int(R2_global > 0),
    }
    rec.update(local_cage_around_B(
        A, B, Opos, Kpos, h_counts, box, prm.local_shell_cut
    ))
    return rec


# =============================================================================
# Event source and block accumulation
# =============================================================================


STAGE3_BASE_COLUMNS = [
    "event_id", "system", "c_M", "frame", "pre_frame", "block",
    "pre_block", "crosses_block_boundary", "complete_block", "time_ps",
    "walker", "A_old_O", "B_new_O", "pair_distance_A", "jump_pre_A",
    "jump_post_A", "axis_cos_pre_post", "pre_nacc", "pre_low_coord",
    "pre_K_capped", "pre_OH_crowded", "pre_ion_contact",
    "pre_n_watO_canonical", "pre_n_cat_canonical", "pre_n_OH_canonical",
    "pre_f_wat_canonical", "pre_f_ion_canonical", "d_AB_pre_A",
    "B_to_A_angle_deg_pre", "B_to_A_is_hbond_pre", "transfer_H_index",
    "n_transferred_H", "transfer_H_unique",
]


@dataclass
class RunningMeans:
    n_rows: int = 0
    sums: Dict[str, float] = field(default_factory=lambda: defaultdict(float))
    counts: Dict[str, int] = field(default_factory=lambda: defaultdict(int))

    def add(self, values: Mapping[str, object]) -> None:
        self.n_rows += 1
        for key, value in values.items():
            try:
                x = float(value)
            except (TypeError, ValueError):
                continue
            if np.isfinite(x):
                self.sums[key] += x
                self.counts[key] += 1

    def record(self) -> Dict[str, object]:
        out: Dict[str, object] = {"n_rows_block": int(self.n_rows)}
        for key in sorted(self.sums):
            n = int(self.counts[key])
            out[key] = self.sums[key] / n if n else np.nan
            out[f"{key}__n"] = n
        return out


GROUP_FIELDS: Dict[str, Tuple[str, ...]] = {
    "overall": (),
    "by_fate": ("fate",),
    "by_relay": ("relay_state",),
    "by_relay_prevdir": ("relay_state", "previous_direction_label"),
    "by_ion_presence": ("ion_presence_state",),
    "by_ion_fraction": ("ion_fraction_state",),
    "by_two_step": ("two_step_state",),
}


EVENT_VALUE_COLUMNS = [
    "d_AB_pre_A", "B_to_A_is_hbond_pre", "B_to_A_angle_deg_pre",
    "nacc_A_pre", "R_fwd_1", "R_back_1", "R_side_1", "R_total_1",
    "Delta_R_1", "Pi_R_1", "mean_cos_C_to_B_vs_AB", "dead_end",
    "relay_available", "relay_forward_biased", "relay_backward_biased",
    "relay_neutral_fb", "best_forward_cos_C",
    "best_forward_angle_CH_to_B_deg", "best_forward_r_CB_A",
    "R_fwd_2_any", "R_fwd_2_local", "R_fwd_2_global",
    "has_two_step_local", "has_two_step_global", "local_n_watO_B",
    "local_n_cat_B", "local_n_OH_B", "local_n_OH_B_including_A",
    "reactive_A_in_local_shell", "local_f_wat_B", "local_f_cat_B",
    "local_f_OH_B", "ion_crowding_B", "jump_dr_A", "jump_dr2_A2",
    "cos_prev_current", "next_direction_cos", "next_event_dt_ps",
    "is_backhop", "is_single", "is_forward", "P_next_forward",
    "P_next_backward", "set_walker_disagree",
]


EVENT_OUTPUT_COLUMNS = [
    "event_id", "system", "c_M", "frame", "pre_frame", "block",
    "complete_block", "walker", "A_old_O", "B_new_O", "fate",
    "set_fate", "set_walker_disagree", "time_ps", "stage3_pre_nacc",
    "stage3_d_AB_pre_A", "stage3_B_to_A_angle_deg_pre",
    "stage3_B_to_A_is_hbond_pre", "nacc_A_pre", "d_AB_pre_A",
    "B_to_A_angle_deg_pre", "B_to_A_is_hbond_pre", "transfer_H_index",
    "n_transferred_H", "transfer_H_unique", "jump_dx_A", "jump_dy_A",
    "jump_dz_A", "jump_dr_A", "jump_dr2_A2", "cos_prev_current",
    "previous_direction_label", "next_direction_cos", "next_direction_label",
    "next_event_dt_ps", "R_fwd_1", "R_back_1", "R_side_1", "R_total_1",
    "Delta_R_1", "Pi_R_1", "mean_cos_C_to_B_vs_AB", "dead_end",
    "relay_available", "relay_forward_biased", "relay_backward_biased",
    "relay_neutral_fb", "best_forward_cos_C",
    "best_forward_angle_CH_to_B_deg", "best_forward_r_CB_A",
    "R_fwd_2_any", "R_fwd_2_local", "R_fwd_2_global",
    "has_two_step_local", "has_two_step_global", "local_n_watO_B",
    "local_n_cat_B", "local_n_OH_B", "local_n_OH_B_including_A",
    "reactive_A_in_local_shell", "local_f_wat_B", "local_f_cat_B",
    "local_f_OH_B", "ion_crowding_B",
]


class EventWriter:
    def __init__(self, path: Path, enabled: bool):
        self.enabled = bool(enabled)
        self.path = Path(path)
        self.handle = None
        self.writer = None
        if self.enabled:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.handle = gzip.open(
                self.path, "wt", newline="", compresslevel=6
            )
            self.writer = csv.DictWriter(
                self.handle, fieldnames=EVENT_OUTPUT_COLUMNS,
                extrasaction="ignore"
            )
            self.writer.writeheader()

    def write(self, row: Mapping[str, object]) -> None:
        if self.writer is not None:
            self.writer.writerow({k: row.get(k, "") for k in EVENT_OUTPUT_COLUMNS})

    def close(self) -> None:
        if self.handle is not None:
            self.handle.close()
            self.handle = None


def primary_suffix(commitment_ps: float) -> str:
    return _clean_float(commitment_ps)


def load_stage3_events(stage3_dir: Path, system: str,
                       prm: D.Params, max_frames: Optional[int]) -> Tuple[pd.DataFrame, Dict[str, object], Dict[str, object]]:
    system_dir = Path(stage3_dir) / system
    event_path = system_dir / "stage3_events.csv.gz"
    diag_path = system_dir / "stage3_diagnostics.csv"
    provenance_path = system_dir / "provenance.json"
    for path in [event_path, diag_path, provenance_path]:
        if not path.exists():
            raise FileNotFoundError(path)

    suffix = primary_suffix(prm.commitment_ps)
    fate_col = f"fate_tc{suffix}"
    set_fate_col = f"set_fate_tc{suffix}"
    disagree_col = f"set_walker_disagree_tc{suffix}"
    usecols = STAGE3_BASE_COLUMNS + [fate_col, set_fate_col, disagree_col]

    events = pd.read_csv(event_path, compression="gzip", usecols=usecols)
    events = events.rename(columns={
        fate_col: "fate",
        set_fate_col: "set_fate",
        disagree_col: "set_walker_disagree",
    })
    if max_frames is not None:
        events = events[pd.to_numeric(events["frame"]) < int(max_frames)].copy()
    events = events.sort_values(["frame", "event_id"]).reset_index(drop=True)

    required_fates = set(events.loc[
        events["complete_block"].astype(int) == 1, "fate"
    ].dropna().astype(str))
    if not required_fates.issubset(set(FATES)):
        raise RuntimeError(
            f"{system}: complete-block Stage 3 fates include {sorted(required_fates)}"
        )
    if events["event_id"].duplicated().any():
        raise RuntimeError(f"{system}: duplicate Stage 3 event_id values")
    if not (events["system"].astype(str) == system).all():
        raise RuntimeError(f"{system}: mixed systems in Stage 3 catalogue")

    diag = pd.read_csv(diag_path)
    if len(diag) != 1:
        raise RuntimeError(f"{system}: expected one Stage 3 diagnostics row")
    if max_frames is None:
        expected_rows = int(diag.iloc[0]["n_events_catalogued"])
        if len(events) != expected_rows:
            raise RuntimeError(
                f"{system}: Stage 3 catalogue rows {len(events):,} do not match "
                f"diagnostics {expected_rows:,}"
            )
    provenance = json.load(open(provenance_path))

    stage3_params = provenance.get("parameters", {})
    comparisons = {
        "saved_dt_fs": prm.saved_dt_fs,
        "block_ps": prm.block_ps,
        "commitment_ps": prm.commitment_ps,
        "hb_oo_cut": prm.hb_oo_cut,
        "hb_angle_cut": prm.hb_angle_cut,
        "local_shell_cut": prm.local_shell_cut,
    }
    for key, current in comparisons.items():
        if key not in stage3_params or not np.isclose(
            float(stage3_params[key]), float(current)
        ):
            raise RuntimeError(
                f"{system}: Stage 3 parameter {key}={stage3_params.get(key)} "
                f"does not match Stage 4 value {current}"
            )

    return events, diag.iloc[0].to_dict(), provenance


def fingerprint_events(events: pd.DataFrame, complete_only: bool) -> str:
    h = hashlib.sha256()
    frame = events
    if complete_only:
        frame = frame[frame["complete_block"].astype(int) == 1]
    for row in frame.itertuples(index=False):
        line = (
            f"{row.system},{int(row.frame)},{int(row.walker)},"
            f"{int(row.A_old_O)},{int(row.B_new_O)}\n"
        ).encode()
        h.update(line)
    return h.hexdigest()


# =============================================================================
# Per-system analysis
# =============================================================================


def analyse_system(system: str, root: Path, traj_name: str,
                   stage3_dir: Path, prm: D.Params, cfg: Stage4Config,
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

    events, stage3_diag, stage3_provenance = load_stage3_events(
        stage3_dir, system, prm, max_frames
    )
    n_catalog_all = int(len(events))
    n_catalog_complete = int(
        (events["complete_block"].astype(int) == 1).sum()
    )

    fp_all = fingerprint_events(events, complete_only=False)
    fp_complete = fingerprint_events(events, complete_only=True)
    expected_fp_all = str(stage3_diag["event_fingerprint_sha256_all"])
    expected_fp_complete = str(stage3_diag["event_fingerprint_sha256_complete"])
    if max_frames is None:
        if fp_all != expected_fp_all or fp_complete != expected_fp_complete:
            raise RuntimeError(
                f"{system}: Stage 3 catalogue fingerprint mismatch"
            )

    bframes = D.block_frames(prm.block_ps, prm.saved_dt_fs)
    target_frames = int(meta["n_frames_hint"])
    if max_frames is not None:
        target_frames = min(target_frames, int(max_frames))
    expected_blocks = D.n_complete_blocks(
        target_frames, prm.block_ps, prm.saved_dt_fs
    )

    print("\n" + "=" * 100)
    print(f"STAGE 4 | {system}: c={c_M:g} M, N_OH={n_oh}")
    print(f"  Stage 3 catalogue : {stage3_dir / system / 'stage3_events.csv.gz'}")
    print(f"  catalogue rows    : {n_catalog_all:,} "
          f"({n_catalog_complete:,} complete-block)")
    print(f"  relay criterion   : donor to B; r<{prm.hb_oo_cut:g} A, "
          f"angle>{prm.hb_angle_cut:g} deg")
    print(f"  cone cos          : {cfg.cone_cos:g}")
    print(f"  ion fraction cut  : {cfg.ion_fraction_cut:g}")
    print("=" * 100, flush=True)

    groups: Dict[str, Dict[Tuple[object, ...], RunningMeans]] = {
        name: defaultdict(RunningMeans) for name in GROUP_FIELDS
    }

    writer = EventWriter(outdir / "stage4_events.csv.gz", write_events)

    O_idx = H_idx = K_idx = None
    prev: Optional[Dict[str, object]] = None
    event_pointer = 0
    pending_by_walker: Dict[int, Dict[str, object]] = {}
    last_jump_by_walker: Dict[int, np.ndarray] = {}

    n_frames = 0
    fallback_frames = 0
    n_processed = 0
    n_complete_aggregated = 0
    n_written = 0
    n_without_next = 0
    n_catalog_trajectory_mismatch = 0
    n_stage3_geometry_mismatch = 0
    n_transfer_H_nonunique = 0
    max_nacc_diff = 0.0
    max_dAB_diff = 0.0
    max_angle_diff = 0.0

    stage4_fp_all = hashlib.sha256()
    stage4_fp_complete = hashlib.sha256()

    def add_group(grouping: str, block: int,
                  states: Sequence[object], values: Mapping[str, object]) -> None:
        key = tuple(states) + (int(block),)
        groups[grouping][key].add(values)

    def aggregate_event(rec: Dict[str, object]) -> None:
        nonlocal n_complete_aggregated
        if int(rec["complete_block"]) != 1:
            return
        block = int(rec["block"])
        fate = str(rec["fate"])
        if fate not in FATES:
            raise RuntimeError(
                f"{system}: complete event {rec['event_id']} has fate {fate}"
            )

        next_label = str(rec["next_direction_label"])
        values = {key: rec.get(key, np.nan) for key in EVENT_VALUE_COLUMNS}
        values.update({
            "is_backhop": float(fate == "backhop"),
            "is_single": float(fate == "single"),
            "is_forward": float(fate == "forward"),
            "P_next_forward": (
                1.0 if next_label == "forward" else
                0.0 if next_label in {"backward", "side"} else np.nan
            ),
            "P_next_backward": (
                1.0 if next_label == "backward" else
                0.0 if next_label in {"forward", "side"} else np.nan
            ),
        })

        relay_state = (
            "relay_available" if int(rec["R_fwd_1"]) >= 1 else "dead_end"
        )
        ion_presence = (
            "ion_present" if (
                float(rec["local_n_cat_B"]) + float(rec["local_n_OH_B"])
            ) >= 1 else "ion_free"
        )
        ion_fraction = (
            f"ion_crowding>={cfg.ion_fraction_cut:g}"
            if float(rec["ion_crowding_B"]) >= cfg.ion_fraction_cut
            else f"ion_crowding<{cfg.ion_fraction_cut:g}"
        )
        two_step = (
            "two_step" if int(rec["has_two_step_local"]) >= 1
            else "no_two_step"
        )

        add_group("overall", block, (), values)
        add_group("by_fate", block, (fate,), values)
        add_group("by_relay", block, (relay_state,), values)
        prev_label = str(rec["previous_direction_label"])
        if prev_label in {"forward", "backward", "side"}:
            add_group(
                "by_relay_prevdir", block,
                (relay_state, prev_label), values
            )
        add_group("by_ion_presence", block, (ion_presence,), values)
        add_group("by_ion_fraction", block, (ion_fraction,), values)
        add_group("by_two_step", block, (two_step,), values)
        n_complete_aggregated += 1

    def finalize_event(rec: Dict[str, object],
                       next_jump: Optional[np.ndarray],
                       next_time_ps: Optional[float]) -> None:
        nonlocal n_written, n_without_next
        if next_jump is None:
            rec["next_direction_cos"] = np.nan
            rec["next_direction_label"] = "none"
            rec["next_event_dt_ps"] = np.nan
            n_without_next += 1
        else:
            c = cos_between(rec["_jump_vector"], next_jump)
            rec["next_direction_cos"] = c
            rec["next_direction_label"] = classify_cone(c, cfg.cone_cos)
            rec["next_event_dt_ps"] = float(next_time_ps - rec["time_ps"])

        rec.pop("_jump_vector", None)
        aggregate_event(rec)
        writer.write(rec)
        n_written += 1

    try:
        for frame, symbols, coords in D.iter_xyz(
                xyz, n_atoms, True, max_frames):
            if O_idx is None:
                O_idx, H_idx, K_idx = D.species_indices(symbols)
            Opos = coords[O_idx]
            Hpos = coords[H_idx]
            Kpos = coords[K_idx] if len(K_idx) else np.zeros((0, 3))
            oh_mask, h_to_o, h_counts, fallback = D.assign_hydroxide(
                Opos, Hpos, box, n_oh,
                prm.oh_switch_r0, prm.oh_switch_a
            )
            if fallback:
                fallback_frames += 1
            cur = {
                "Opos": Opos,
                "Hpos": Hpos,
                "Kpos": Kpos,
                "oh_mask": oh_mask,
                "h_to_o": h_to_o,
                "h_counts": h_counts,
            }

            if prev is not None:
                start = event_pointer
                while (
                    event_pointer < len(events)
                    and int(events.iloc[event_pointer]["frame"]) == int(frame)
                ):
                    event_pointer += 1
                frame_events = events.iloc[start:event_pointer]

                for source in frame_events.itertuples(index=False):
                    A = int(source.A_old_O)
                    B = int(source.B_new_O)
                    walker = int(source.walker)

                    if int(source.pre_frame) != frame - 1:
                        n_catalog_trajectory_mismatch += 1
                    if not bool(prev["oh_mask"][A]):
                        n_catalog_trajectory_mismatch += 1
                    if bool(prev["oh_mask"][B]):
                        n_catalog_trajectory_mismatch += 1
                    if bool(oh_mask[A]):
                        n_catalog_trajectory_mismatch += 1
                    if not bool(oh_mask[B]):
                        n_catalog_trajectory_mismatch += 1

                    jumps = D.jump_vectors(prev["Opos"], Opos, A, B, box)
                    jump_v = np.asarray(jumps.dstr, dtype=float)
                    jump_dr2 = float(np.dot(jump_v, jump_v))

                    geometry = transfer_geometry(
                        A, B, prev["Opos"], prev["Hpos"],
                        prev["h_to_o"], h_to_o, box, prm
                    )
                    if not int(geometry["transfer_H_unique"]):
                        n_transfer_H_nonunique += 1
                    relay = relay_metrics(
                        A, B, prev["Opos"], prev["Hpos"], prev["Kpos"],
                        prev["h_to_o"], prev["h_counts"], box, prm, cfg
                    )

                    nacc_diff = abs(
                        float(relay["nacc_A_pre"]) - float(source.pre_nacc)
                    )
                    dAB_diff = abs(
                        float(geometry["d_AB_pre_A"])
                        - float(source.d_AB_pre_A)
                    )
                    angle_source = float(source.B_to_A_angle_deg_pre)
                    angle_calc = float(geometry["B_to_A_angle_deg_pre"])
                    if np.isfinite(angle_source) and np.isfinite(angle_calc):
                        angle_diff = abs(angle_calc - angle_source)
                    elif np.isnan(angle_source) and np.isnan(angle_calc):
                        angle_diff = 0.0
                    else:
                        angle_diff = np.inf
                    max_nacc_diff = max(max_nacc_diff, nacc_diff)
                    max_dAB_diff = max(max_dAB_diff, dAB_diff)
                    max_angle_diff = max(max_angle_diff, angle_diff)
                    if (
                        nacc_diff > 0
                        or dAB_diff > 1e-10
                        or angle_diff > 1e-10
                        or int(geometry["B_to_A_is_hbond_pre"])
                        != int(source.B_to_A_is_hbond_pre)
                    ):
                        n_stage3_geometry_mismatch += 1

                    previous_jump = last_jump_by_walker.get(walker)
                    cos_prev = cos_between(previous_jump, jump_v)
                    time_ps = float(source.time_ps)

                    previous_event = pending_by_walker.pop(walker, None)
                    if previous_event is not None:
                        finalize_event(previous_event, jump_v, time_ps)

                    rec: Dict[str, object] = {
                        "event_id": int(source.event_id),
                        "system": system,
                        "c_M": c_M,
                        "frame": int(source.frame),
                        "pre_frame": int(source.pre_frame),
                        "block": int(source.block),
                        "complete_block": int(source.complete_block),
                        "walker": walker,
                        "A_old_O": A,
                        "B_new_O": B,
                        "fate": str(source.fate),
                        "set_fate": str(source.set_fate),
                        "set_walker_disagree": float(source.set_walker_disagree)
                        if pd.notna(source.set_walker_disagree) else np.nan,
                        "time_ps": time_ps,
                        "stage3_pre_nacc": float(source.pre_nacc),
                        "stage3_d_AB_pre_A": float(source.d_AB_pre_A),
                        "stage3_B_to_A_angle_deg_pre": float(
                            source.B_to_A_angle_deg_pre
                        ),
                        "stage3_B_to_A_is_hbond_pre": int(
                            source.B_to_A_is_hbond_pre
                        ),
                        "jump_dx_A": float(jump_v[0]),
                        "jump_dy_A": float(jump_v[1]),
                        "jump_dz_A": float(jump_v[2]),
                        "jump_dr_A": float(math.sqrt(jump_dr2)),
                        "jump_dr2_A2": jump_dr2,
                        "cos_prev_current": cos_prev,
                        "previous_direction_label": classify_cone(
                            cos_prev, cfg.cone_cos
                        ),
                        "next_direction_cos": np.nan,
                        "next_direction_label": "none",
                        "next_event_dt_ps": np.nan,
                        "_jump_vector": jump_v,
                        **geometry,
                        **relay,
                    }
                    pending_by_walker[walker] = rec
                    last_jump_by_walker[walker] = jump_v

                    fp_line = (
                        f"{system},{int(source.frame)},{walker},{A},{B}\n"
                    ).encode()
                    stage4_fp_all.update(fp_line)
                    if int(source.complete_block):
                        stage4_fp_complete.update(fp_line)
                    n_processed += 1

            prev = cur
            n_frames = int(frame + 1)
            if progress and n_frames % int(progress) == 0:
                print(
                    f"    {system}: {n_frames:,} frames; "
                    f"processed {n_processed:,}/{n_catalog_all:,} events",
                    flush=True
                )

        for walker in sorted(pending_by_walker):
            finalize_event(pending_by_walker[walker], None, None)
        pending_by_walker.clear()
    finally:
        writer.close()

    if event_pointer != len(events):
        raise RuntimeError(
            f"{system}: only consumed {event_pointer:,}/{len(events):,} "
            "Stage 3 catalogue events"
        )

    block_rows: List[Dict[str, object]] = []
    for grouping, grouped in groups.items():
        fields = GROUP_FIELDS[grouping]
        for key, accumulator in grouped.items():
            state_values = key[:-1]
            block = int(key[-1])
            rec: Dict[str, object] = {
                "system": system,
                "c_M": c_M,
                "_grouped": grouping,
                "block": block,
            }
            rec.update(dict(zip(fields, state_values)))
            rec.update(accumulator.record())
            block_rows.append(rec)
    blocks = D.order_by_system(pd.DataFrame(block_rows))

    if not blocks.empty:
        duplicate_keys = ["_grouped", "block"]
        for field in sorted({f for fields in GROUP_FIELDS.values() for f in fields}):
            if field in blocks.columns:
                duplicate_keys.append(field)
        # NaN in unused state columns is expected; duplicated() handles them
        # consistently for rows of the same grouping.
        if blocks.duplicated(subset=duplicate_keys, keep=False).any():
            dup = blocks[blocks.duplicated(
                subset=duplicate_keys, keep=False
            )]
            raise RuntimeError(
                f"{system}: duplicate block-state rows detected:\n"
                + dup.head(20).to_string(index=False)
            )

    expected_complete = int(
        pd.to_numeric(events["complete_block"]).astype(int).sum()
    )
    fallback_fraction = fallback_frames / n_frames if n_frames else np.nan

    diagnostics = pd.DataFrame([{
        "system": system,
        "c_M": c_M,
        "n_OH": n_oh,
        "n_frames": n_frames,
        "expected_n_frames": target_frames,
        "n_complete_blocks": expected_blocks,
        "stage3_events_all": n_catalog_all,
        "stage3_events_complete": expected_complete,
        "stage4_events_processed": n_processed,
        "stage4_events_written": n_written,
        "stage4_events_complete_aggregated": n_complete_aggregated,
        "events_without_next_hop": n_without_next,
        "fallback_frames": fallback_frames,
        "fallback_fraction": fallback_fraction,
        "catalogue_trajectory_mismatches": n_catalog_trajectory_mismatch,
        "stage3_geometry_mismatches": n_stage3_geometry_mismatch,
        "n_transfer_H_nonunique": n_transfer_H_nonunique,
        "max_abs_nacc_diff_vs_stage3": max_nacc_diff,
        "max_abs_dAB_diff_vs_stage3": max_dAB_diff,
        "max_abs_angle_diff_vs_stage3": max_angle_diff,
        "stage3_fingerprint_sha256_all": expected_fp_all,
        "stage3_fingerprint_sha256_complete": expected_fp_complete,
        "stage4_fingerprint_sha256_all": stage4_fp_all.hexdigest(),
        "stage4_fingerprint_sha256_complete": stage4_fp_complete.hexdigest(),
        "stage3_source_sha256": stage3_provenance.get("stage3_source_sha256", ""),
        "stage4_source_sha256": SOURCE_SHA256,
        "stage4_config_sha256": cfg.digest(),
        "event_catalogue_written": int(write_events),
        "event_catalogue_path": str(outdir / "stage4_events.csv.gz")
        if write_events else "",
    }])

    print(
        f"  {system}: {n_frames:,} frames; {n_processed:,} catalogue events; "
        f"{n_complete_aggregated:,} complete-block events",
        flush=True
    )
    print(
        f"  {system}: Stage 3 geometry mismatches={n_stage3_geometry_mismatch}; "
        f"catalogue/trajectory mismatches={n_catalog_trajectory_mismatch}",
        flush=True
    )

    return {"blocks": blocks, "diagnostics": diagnostics}


# =============================================================================
# Invariants
# =============================================================================


def build_invariants(parts: Dict[str, pd.DataFrame],
                     check_reference: bool) -> D.InvariantSet:
    inv = D.InvariantSet(STAGE)
    blocks = parts.get("blocks", pd.DataFrame())
    diag = parts.get("diagnostics", pd.DataFrame())

    def source_closure():
        if diag.empty:
            return False, "no diagnostics"
        ok = bool((
            (diag["stage3_events_all"] == diag["stage4_events_processed"])
            & (diag["stage3_events_all"] == diag["stage4_events_written"])
            & (diag["stage3_events_complete"]
               == diag["stage4_events_complete_aggregated"])
        ).all())
        return ok, (
            f"all={int(diag['stage4_events_processed'].sum()):,}; "
            f"complete={int(diag['stage4_events_complete_aggregated'].sum()):,}"
        )
    inv.add("stage3_event_source_closure",
            "Stage 4 consumes every Stage 3 event exactly once",
            source_closure, fatal=True)

    def fingerprints():
        if diag.empty:
            return False, "no diagnostics"
        ok = bool((
            (diag["stage3_fingerprint_sha256_all"]
             == diag["stage4_fingerprint_sha256_all"])
            & (diag["stage3_fingerprint_sha256_complete"]
               == diag["stage4_fingerprint_sha256_complete"])
        ).all())
        return ok, f"verified={int(ok)}/{len(diag)} system rows"
    inv.add("event_fingerprints_match_stage3",
            "exact event identity is inherited from Stage 3",
            fingerprints, fatal=True)

    def geometry():
        if diag.empty:
            return False, "no diagnostics"
        mismatch = int(diag["stage3_geometry_mismatches"].sum())
        trajectory = int(diag["catalogue_trajectory_mismatches"].sum())
        max_d = float(diag["max_abs_dAB_diff_vs_stage3"].max())
        max_a = float(diag["max_abs_angle_diff_vs_stage3"].max())
        ok = mismatch == 0 and trajectory == 0 and max_d <= 1e-10 and max_a <= 1e-10
        return ok, (
            f"geometry_mismatch={mismatch}; trajectory_mismatch={trajectory}; "
            f"max_dAB={max_d:.3e}; max_angle={max_a:.3e}"
        )
    inv.add("stage3_geometry_closure",
            "shared event geometry reproduces Stage 3",
            geometry, fatal=True)

    def blocks_ok():
        if blocks.empty or diag.empty:
            return False, "no blocks or diagnostics"
        overall = blocks[blocks["_grouped"].astype(str) == "overall"]
        bad = []
        for row in diag.itertuples(index=False):
            g = overall[overall["system"] == row.system]
            if len(g) != int(row.n_complete_blocks):
                bad.append(
                    f"{row.system}:{len(g)}/{int(row.n_complete_blocks)}"
                )
        return not bad, "complete physical blocks" if not bad else "; ".join(bad)
    inv.add("block_counts", "one overall row per complete block",
            blocks_ok, fatal=True)

    def trajectory_length():
        if diag.empty:
            return False, "no diagnostics"
        ok = bool((diag["n_frames"] == diag["expected_n_frames"]).all())
        detail = ", ".join(
            f"{r.system}:{int(r.n_frames)}/{int(r.expected_n_frames)}"
            for r in diag.itertuples(index=False)
        )
        return ok, detail
    inv.add("trajectory_length",
            "trajectory length matches Stage 0/Stage 3 metadata",
            trajectory_length, fatal=True)

    def fallback_ok():
        if diag.empty:
            return False, "no diagnostics"
        value = float(diag["fallback_fraction"].max())
        return value < 1e-3, f"max fallback fraction={value:.3e}"
    inv.add("identity_fallback_rare",
            "trajectory geometry uses stable hydroxide identity",
            fallback_ok, fatal=True)

    def old_carrier():
        if blocks.empty:
            return False, "no blocks"
        overall = blocks[blocks["_grouped"].astype(str) == "overall"]
        if overall.empty or "R_back_1" not in overall:
            return False, "R_back_1 absent"
        values = overall.groupby("system")["R_back_1"].mean()
        pinned = bool((values > 0.8).all())
        detail = ", ".join(f"{s}:{v:.4f}" for s, v in values.items())
        return not pinned, detail
    inv.add("old_carrier_excluded",
            "pre-event frame prevents counting A as a water relay",
            old_carrier, fatal=True)

    def next_memory():
        if not check_reference:
            return True, "reference checks disabled"
        if blocks.empty:
            return False, "no blocks"
        overall = blocks[blocks["_grouped"].astype(str) == "overall"]
        bad = []
        for system, group in overall.groupby("system"):
            value = float(group["next_direction_cos"].mean())
            c = round(float(D.system_meta(system)["c_M"]), 2)
            ref = D.REFERENCE["C1_over_C0"].get(c)
            if ref is None:
                continue
            deviation = 100.0 * (value - ref) / abs(ref)
            if abs(deviation) > 5.0:
                bad.append(
                    f"{system}:{value:.4f} vs {ref:.4f} ({deviation:+.2f}%)"
                )
        return not bad, "agrees with Stage 1" if not bad else "; ".join(bad)
    inv.add("next_cos_matches_stage1",
            "next event of the same walker reproduces C1/C0",
            next_memory, fatal=check_reference)

    return inv


# =============================================================================
# CLI
# =============================================================================


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Stage 4 relay analysis using the locked Stage 3 event catalogue.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("--root", default=".")
    ap.add_argument("--systems", nargs="+", default=D.SYSTEM_ORDER)
    ap.add_argument("--trajectory-name", default="md_trajectory.xyz")
    ap.add_argument("--stage3-dir", required=True, type=Path)
    ap.add_argument("--outdir", default="results/tables/stage4_relay")
    ap.add_argument("--cone-cos", type=float, default=DEFAULT_CONE_COS)
    ap.add_argument("--ion-fraction-cut", type=float,
                    default=DEFAULT_ION_FRACTION_CUT)
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--progress", type=int, default=200000)
    ap.add_argument("--write-events", action="store_true")
    ap.add_argument("--no-reference-checks", action="store_true")
    ap.add_argument("--show-config", action="store_true")
    D.Params.add_arguments(ap)
    return ap


def main() -> None:
    args = build_parser().parse_args()
    prm = D.Params.from_args(args)
    cfg = Stage4Config(
        cone_cos=float(args.cone_cos),
        ion_fraction_cut=float(args.ion_fraction_cut),
    )
    cfg.validate()
    variant = cfg.variant_tag(prm)

    if args.show_config:
        print(f"definitions version : {D.__version__}")
        print(f"stage4 source       : {STAGE_VERSION}")
        print(f"stage4 variant tag  : {variant}")
        print("stage0 params       : " + json.dumps(
            prm.to_dict(), sort_keys=True
        ))
        print("stage4 config       : " + json.dumps(
            cfg.to_dict(), sort_keys=True
        ))
        print(f"stage0 digest       : {params_digest(prm)}")
        print(f"stage4 digest       : {cfg.digest()}")
        return

    root = Path(args.root).resolve()
    stage3_dir = Path(args.stage3_dir).resolve()
    base = Path(args.outdir).resolve()
    variant_dir = base / variant
    variant_dir.mkdir(parents=True, exist_ok=True)

    print("#" * 100)
    print(f"STAGE 4 — RELAY AND NETWORK MEMORY v{STAGE_VERSION}")
    print(f"  definitions : v{D.__version__}")
    print(f"  variant     : {variant}")
    print(f"  Stage 3     : {stage3_dir}")
    print(f"  output      : {variant_dir}/<system>/")
    print(f"  event output: {'ON' if args.write_events else 'OFF'}")
    print("#" * 100, flush=True)

    merged: Dict[str, List[pd.DataFrame]] = defaultdict(list)
    for system in args.systems:
        system_dir = variant_dir / system
        system_dir.mkdir(parents=True, exist_ok=True)
        result = analyse_system(
            system=system,
            root=root,
            traj_name=args.trajectory_name,
            stage3_dir=stage3_dir,
            prm=prm,
            cfg=cfg,
            outdir=system_dir,
            max_frames=args.max_frames,
            progress=args.progress,
            write_events=args.write_events,
        )
        for key, table in result.items():
            if table is not None and not table.empty:
                path = system_dir / f"stage4_{key}.csv"
                table.to_csv(path, index=False)
                print(f"  wrote {path}  rows={len(table):,}")
                merged[key].append(table)

        D.write_provenance(system_dir, STAGE, prm, {
            "system": system,
            "stage4_source_version": STAGE_VERSION,
            "stage4_source_sha256": SOURCE_SHA256,
            "stage4_config": cfg.to_dict(),
            "stage4_config_sha256": cfg.digest(),
            "stage0_parameter_sha256": params_digest(prm),
            "stage4_variant_tag": variant,
            "event_source": str(stage3_dir / system / "stage3_events.csv.gz"),
            "event_source_stage": "stage3_transfer_gate",
            "event_identity_convention": "Stage 3 event_id and continuous walker",
            "frame_convention": "pre-event descriptors at t-1; event at t",
            "relay_criterion": "water oxygen donating an H-bond to B",
            "relay_axis": "A->B; forward cone is positive B->C projection",
            "crowding_convention": "background around B excludes reacting A and central B",
            "outcome_convention": "next event of same walker plus Stage 3 1 ps fate",
            "event_catalogue": "stage4_events.csv.gz" if args.write_events else None,
        })

    combined = {
        key: pd.concat(parts, ignore_index=True)
        for key, parts in merged.items() if parts
    }
    D.write_provenance(variant_dir, STAGE, prm, {
        "systems": list(args.systems),
        "stage4_source_version": STAGE_VERSION,
        "stage4_source_sha256": SOURCE_SHA256,
        "stage4_config": cfg.to_dict(),
        "stage4_config_sha256": cfg.digest(),
        "stage0_parameter_sha256": params_digest(prm),
        "stage4_variant_tag": variant,
        "event_source_root": str(stage3_dir),
    })

    check_reference = not (
        args.no_reference_checks
        or args.max_frames is not None
        or set(args.systems) != set(D.SYSTEM_ORDER)
    )
    if not check_reference:
        print("\nNOTE: production reference checks disabled. Not lockable.")
    invariants = build_invariants(combined, check_reference)
    invariants.run(verbose=True)
    tag = "_".join(args.systems) if len(args.systems) <= 2 else f"{len(args.systems)}systems"
    invariants.to_frame().to_csv(
        variant_dir / f"stage4_invariants_{tag}.csv", index=False
    )
    print(f"\nSTAGE 4 complete -> {variant_dir}/<system>/")


if __name__ == "__main__":
    main()
