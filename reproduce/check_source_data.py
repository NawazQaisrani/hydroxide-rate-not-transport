#!/usr/bin/env python3
"""Consistency checks across the tabulated source data.

Every value in data/source_data/ is copied from the published tables, so it is
rounded. Each check therefore allows for the rounding of the printed digits
(half a unit in the last printed place of every operand) plus a small relative
margin where the paper states that block-averaged factors need not multiply
exactly.

Usage:  python reproduce/check_source_data.py [--data data/source_data]
Exit status is 0 when every check passes and 1 otherwise.
"""
from __future__ import annotations

import argparse
import csv
import sys
from decimal import Decimal
from pathlib import Path


def half_ulp(text: str) -> float:
    """Half a unit in the last printed decimal place of a number string."""
    exp = Decimal(text.strip()).as_tuple().exponent
    return 0.5 * 10.0 ** exp


def load(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as fh:
        return list(csv.DictReader(fh))


def key(row: dict[str, str]) -> tuple[str, str]:
    return (row["system"], row["c_M"] or row["lambda"])


class Checker:
    def __init__(self) -> None:
        self.n_pass = 0
        self.failures: list[str] = []

    def close(self, label: str, got: float, want: float, tol: float) -> None:
        if abs(got - want) <= tol:
            self.n_pass += 1
        else:
            self.failures.append(f"{label}: got {got:.6g}, expected {want:.6g} (tol {tol:.2g})")

    def equal(self, label: str, got: str, want: str) -> None:
        if got.strip() == want.strip():
            self.n_pass += 1
        else:
            self.failures.append(f"{label}: '{got}' != '{want}'")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, default=Path(__file__).resolve().parents[1] / "data" / "source_data")
    args = ap.parse_args()
    d = args.data
    ck = Checker()

    s1 = {("KOH", r["c_M"]): r for r in load(d / "tableS1a_KOH_conditions.csv")}
    s1 |= {("AEM", r["lambda"]): r for r in load(d / "tableS1b_AEM_conditions.csv")}
    s3 = {key(r): r for r in load(d / "tableS3_diffusion_coefficients.csv")}
    s4a = {key(r): r for r in load(d / "tableS4a_exchange_activity.csv")}
    s4b = {key(r): r for r in load(d / "tableS4b_correlation_factors.csv")}
    s4c = {key(r): r for r in load(d / "tableS4c_residence_endpoints.csv")}
    s6a = {key(r): r for r in load(d / "tableS6a_return_reference.csv")}
    s6b = {key(r): r for r in load(d / "tableS6b_entry_connectivity.csv")}
    s7a = {key(r): r for r in load(d / "tableS7a_cross_same_vs_delayed.csv")}
    s2 = {(r["quantity"], r["system"]): r for r in load(d / "tableS2_endpoint_decreases.csv")}
    s5c = {r["quantity"]: r for r in load(d / "tableS5c_AEM_reference_choice.csv")}
    t1 = {r["quantity"]: r for r in load(d / "table1_endpoint_comparison.csv")}

    rich = {"KOH": ("KOH", "0.56"), "AEM": ("AEM", "50")}
    poor = {"KOH": ("KOH", "17.89"), "AEM": ("AEM", "5")}

    # 1. Block counts agree between tables.
    for k, r in s3.items():
        ck.equal(f"n_blk S1 vs S3 {k}", s1[k]["n_blk"], r["n_blk"])
        ck.equal(f"n_blk S3 vs S6a {k}", r["n_blk"], s6a[k]["n_blk"])

    # 2. Additivity D_tot = D_str + D_veh + D_cross (identical origins and lags).
    for k, r in s3.items():
        parts = ["D_str", "D_veh", "D_cross"]
        tol = sum(half_ulp(r[p]) for p in parts + ["D_tot"]) + 1e-12
        ck.close(f"D_tot additivity {k}", sum(float(r[p]) for p in parts), float(r["D_tot"]), tol)

    # 3. Delta_P = P_obs - P_ref (formed within blocks, so allow one extra unit).
    for k, r in s6a.items():
        tol = sum(half_ulp(r[p]) for p in ("P_obs", "P_ref", "Delta_P")) + 0.001
        ck.close(f"Delta_P {k}", float(r["P_obs"]) - float(r["P_ref"]), float(r["Delta_P"]), tol)

    # 4. N_eff = G0 / C0 at the endpoints.
    for k, r in s4c.items():
        g0, c0 = float(r["G0_A2"]), float(s4a[k]["C0_A2"])
        tol = float(r["N_eff"]) * (half_ulp(r["G0_A2"]) / g0) + half_ulp(r["N_eff"])
        ck.close(f"N_eff = G0/C0 {k}", g0 / c0, float(r["N_eff"]), tol)

    # 5. f_eff ~ f_intra * f_inter (block-averaged separately; paper allows a small mismatch).
    for k, r in s4b.items():
        prod = float(r["f_intra"]) * float(r["f_inter"])
        ck.close(f"f_eff ~ f_intra*f_inter {k}", prod, float(r["f_eff"]), 0.05 * float(r["f_eff"]))

    # 6. Fitted cross coefficient quoted in S7a equals S3.
    for k, r in s7a.items():
        ck.close(f"S7a fitted D_cross vs S3 {k}", float(r["D_cross_fitted"]), float(s3[k]["D_cross"]),
                 half_ulp(r["D_cross_fitted"]) + half_ulp(s3[k]["D_cross"]))

    # 7. Endpoint fold/percentage decreases in S2 from the per-condition means.
    def ratio(table, col, sysname):
        a, b = table[rich[sysname]][col], table[poor[sysname]][col]
        r_ = float(a) / float(b)
        rel = half_ulp(a) / float(a) + half_ulp(b) / float(b)
        return r_, rel

    for sysname in ("KOH", "AEM"):
        for q, (tab, col) in {"D_tot_fold": (s3, "D_tot"), "D_str_fold": (s3, "D_str")}.items():
            r_, rel = ratio(tab, col, sysname)
            est = s2[(q, sysname)]["estimate"]
            ck.close(f"S2 {q} {sysname}", r_, float(est), r_ * rel + half_ulp(est))
        r_, rel = ratio(s4c, "Gamma_pair_per_ps", sysname)
        est = s2[("Gamma_pair_fold", sysname)]["estimate"]
        ck.close(f"S2 Gamma_pair_fold {sysname}", r_, float(est), r_ * rel + half_ulp(est))
        for q, tab, col in (("Gamma_raw_pct", s4a, "Gamma_raw_per_ps"), ("f_eff_pct", s4b, "f_eff")):
            r_, rel = ratio(tab, col, sysname)
            pct = 100 * (1 - 1 / r_)
            est = s2[(q, sysname)]["estimate"]
            ck.close(f"S2 {q} {sysname}", pct, float(est), 100 * rel / r_ + half_ulp(est))

    # 8. AEM reference-choice ratios in S5c (lambda=50 column).
    srcs = {"D_tot": (s3, "D_tot"), "D_str": (s3, "D_str"), "f_inter": (s4b, "f_inter"),
            "f_eff": (s4b, "f_eff")}
    for q, (tab, col) in srcs.items():
        r_, rel = ratio(tab, col, "AEM")
        val = s5c[q]["ratio_lambda50_over_lambda5"]
        ck.close(f"S5c {q} lambda50/lambda5", r_, float(val), r_ * rel + half_ulp(val))

    # 9. Main Table 1 agrees with the SI tables at the printed precision.
    t1_src = {
        "Gamma_raw_per_ps": (s4a, "Gamma_raw_per_ps"), "Gamma_pair_per_ps": (s4c, "Gamma_pair_per_ps"),
        "f_intra": (s4b, "f_intra"), "f_inter": (s4b, "f_inter"), "f_eff": (s4b, "f_eff"),
        "P_exact_return": (s6a, "P_obs"), "D_str": (s3, "D_str"), "D_veh": (s3, "D_veh"),
        "D_cross": (s3, "D_cross"), "D_tot": (s3, "D_tot"),
    }
    cols = {"KOH_water_rich": rich["KOH"], "KOH_water_poor": poor["KOH"],
            "AEM_water_rich": rich["AEM"], "AEM_water_poor": poor["AEM"]}
    for q, (tab, col) in t1_src.items():
        for c, k in cols.items():
            a, b = t1[q][c], tab[k][col]
            ck.close(f"Table 1 {q} {c}", float(a), float(b), half_ulp(a) + half_ulp(b))

    # 10. Fig. S10: new-oxygen fraction equals (distinct - 1)/K, and the K = 100 fraction
    #     agrees with the window-length check table; endpoint values quoted in the text.
    s10 = {key(r): r for r in load(d / "figS10_distinct_oxygens.csv")}
    s10w = {key(r): r for r in load(d / "figS10_window_check.csv")}
    for k_, r in s10.items():
        n, f, K = r["distinct_per_window"], r["new_oxygen_fraction"], float(r["K"])
        ck.close(f"S10 fraction {k_}", (float(n) - 1) / K, float(f), half_ulp(n) / K + half_ulp(f))
        ck.equal(f"S10 K100 vs window check {k_}", s10w[k_]["new_oxygen_fraction_K100"], f)
        ck.equal(f"S10 n_blk {k_}", r["n_blk"], s1[k_]["n_blk"])
    for k_, quoted in ((("KOH", "0.56"), 12.2), (("KOH", "17.89"), 4.6), (("AEM", "50"), 13.5), (("AEM", "5"), 5.3)):
        ck.close(f"S10 quoted {k_}", float(s10[k_]["distinct_per_window"]), quoted, 0.05)

    print(f"{ck.n_pass} checks passed, {len(ck.failures)} failed")
    for f in ck.failures:
        print("  FAIL", f)
    return 1 if ck.failures else 0


if __name__ == "__main__":
    sys.exit(main())
