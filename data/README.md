# Data

`source_data/` holds every numerical table of the article and Supporting Information
as CSV, plus the Fig. S10 counts. Values are as printed, so they are rounded; the
unrounded per-block values are in `reproduce/workflow/source_data/`.

## Systems

- **KOH**: aqueous KOH at 333 K, six concentrations 0.56–17.89 M (1–25 formula units, 50–98 waters).
- **AEM**: hydrated anion-exchange membrane at 350 K, λ = 50, 20, 15, 12, 10, 5. AEM transport coefficients are for continuously aqueous intervals.
- Diffusion coefficients come from 10–100 ps fits on complete 1 ns blocks unless stated.

## Conventions

- A column `X` is a block mean; `X_se` is one block standard error. In Table S2, `ci95_low` and `ci95_high` give the 95% interval.
- `system` is KOH or AEM; `c_M` is the KOH concentration (M); `lambda` is the AEM hydration. One of the last two is empty.
- `n_blk` is the number of complete 1 ns blocks.

| Column | Symbol | Unit | Meaning |
|---|---|---|---|
| `D_tot`, `D_str`, `D_veh`, `D_cross` | D | Å² ps⁻¹ | total, structural, vehicular and cross diffusion; D_tot = D_str + D_veh + D_cross |
| `Gamma_raw_per_ps` | Γ_raw | ps⁻¹ | proton transfers per hydroxide per ps spent in water |
| `Gamma_pair_per_ps` | Γ_pair | ps⁻¹ | pair changes per hydroxide per ps |
| `C0_A2` | C₀ = ⟨\|d\|²⟩ | Å² | mean squared single-transfer displacement |
| `G0_A2` | G₀ = ⟨\|g\|²⟩ | Å² | mean squared pair-residence displacement |
| `f_eff` | f_eff = D_str / D_0,raw | – | effective correlation factor |
| `f_intra`, `f_inter` | | – | within-residence and inter-pair factors (f_eff ≈ f_intra·f_inter; averaged per block, so not exactly multiplicative) |
| `f_match`, `rho_ref` | | – | matched-window factor and ρ_ref = D_0,match / D_0,raw |
| `N_raw`, `N_eff` | | – | transfers per complete residence; N_eff = G₀/C₀ |
| `mean_residence_ps` | ⟨Δt⟩ | ps | mean residence duration |
| `P_obs`, `P_ref`, `Delta_P` | | – | observed exact return, uniform-choice reference, their difference |
| `coverage` | | – | fraction of classified exits whose destination is in the eligible candidate set |
| `p0_A` | p₀,A | – | fraction of pair entries with no alternative water donor to A |
| `P_exact_given_s`, `R1_s` | | – | return and adjacent signed ratio within coordination class *s* |
| `same_residence`, `delayed_K30`, `internal_exchange`, `onward`, `branch_back`, `exact_return` | | Å² ps⁻¹ | contributions to the structural–vehicular cross coefficient |

Definitions are given in the Methods and Supplementary Notes 1–6 of the article.
`python reproduce/check_source_data.py` runs 162 checks on these tables (additivity,
ΔP = P_obs − P_ref, N_eff = G₀/C₀, endpoint ratios, agreement between tables and
with the values quoted in the text), each within the rounding of the printed digits.

## Transfer events and pair catalogues (Zenodo)

The event records are too large for this repository. They will be archived on Zenodo
as `Paper1_records.zip` (DOI to be added); until then they are available from the
corresponding author. Unpack the archive into `reproduce/records/` and run
`make figures` again: it then also checks the KOH transfer events against the Stage-1
correlations, the AEM pair catalogues against the per-block tables, and recomputes
the Fig. S10 counts.

```bash
unzip Paper1_records.zip -d reproduce/records/
make figures
```

| Folder | Content |
|---|---|
| `KOH/complete_block_events/<system>/events.npz` | every transfer in complete 1 ns blocks: frame, block, walker, event_id, old_o, new_o, jump_vec_A |
| `AEM/transfer_events/AEM_T350K_lambda<l>/events.npz` | every transfer on continuously aqueous hydroxide paths in complete 1 ns blocks |
| `AEM_pair_catalogues/T350K/lambda<l>/<run>/` | pair-residence episodes and the structural, vehicular and total displacement of every residence |

Frames are saved every 5 fs; no dwell filter is applied. In the AEM a walker is one
continuously aqueous hydroxide path: a captured and released hydroxide starts a new walker.
