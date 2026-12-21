# Rate Is Not Transport: Proton-Transfer Correlations Limit Hydroxide Diffusion under Water Scarcity

Data and code for

> M. N. Qaisrani, J. Hänseroth, M. E. Tuckerman and C. Dreßler,
> *Rate Is Not Transport: Proton-Transfer Correlations Limit Hydroxide Diffusion under Water Scarcity* (submitted, 2026).

Hydroxide diffuses through water mainly by proton transfer, but many transfers
reverse. Using machine-learned molecular dynamics of aqueous KOH (0.56–17.89 M,
333 K) and a hydrated anion-exchange membrane (λ = 50–5, 350 K), the article
shows that water scarcity reduces diffusion about fourteenfold while the
transfer rate falls by only 8.5–24%: the loss comes from increasingly cancelling
transfer correlations.

## Rebuild the figures

```bash
pip install -r requirements.txt            # Python 3.12; or: conda env create -f environment.yml
make check                                 # 162 checks on the tables in data/source_data
make figures                               # rebuilds all figures and compares them with figures/published
```

`make figures` recomputes the summary tables from the stored per-block results, runs
the plotting scripts, and compares every figure with the published PDF at 144 dpi.
With the library versions in `requirements.txt`, all 16 figures (Figs. 1–5, S1–S10)
and all recomputed tables are identical to the published ones.

## Layout

```
data/source_data/   every number in the article and SI tables, as CSV (see data/README.md)
figures/published/  the published figures
reproduce/          make_figures.py and the checks; workflow/ holds the plotting scripts
                    and the per-block results they read
analysis/           the analysis code that produced the per-block results from the
                    trajectories, with one bash script per system (see analysis/README.md)
```

## Where each figure comes from

Scripts are in `reproduce/workflow/`.

| Figure | Script | Input |
|---|---|---|
| 1 | illustration | `reproduce/artwork/` |
| 2, 3, 4, S6 | `plots/final_layout.py` | `plots/main/data/`, `source_data/pair_residences/` |
| 5, S5, Table S6 | `plots/mechanism_figures.py` | `source_data/mechanism/condition_measures.csv` |
| S1, S4, S7, S8, S9 | `plots/supplementary/build_figures.py` | `plots/supplementary/data/` |
| S2, S3 | published vector panels, checked by `reproduce/check_S2_S3.py` | `source_data/koh_stage1/` |
| S10 | `plots/figS10_distinct_oxygens.py` | `data/source_data/figS10_*.csv` |

## Data

The trajectories come from the parent studies (aqueous KOH: Hänseroth *et al.*,
*J. Chem. Phys.* 163, 2025; membrane: Hänseroth *et al.*, *Energy Environ. Mater.*,
in press, 2026, arXiv:2603.13705) and are not stored here. The transfer events and
pair catalogues of the 12 conditions will be archived on Zenodo; see `data/README.md`.

## Licence

Code: MIT (`LICENSE`). Data and figures: CC BY 4.0 (`LICENSE-DATA`).

## Citation

Please cite the article (`CITATION.cff`).

## Contact

Muhammad Nawaz Qaisrani, Institute of Physics, Technische Universität Ilmenau,
muhammad-nawaz.qaisrani@tu-ilmenau.de
