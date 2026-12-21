# Analysis code

This is the code that turned the trajectories into the per-block results stored in
`reproduce/workflow/source_data/`. It needs the trajectories of the parent studies
and, for the densest systems, several hours and tens of GB of disk per condition.
You do not need it to rebuild the figures (`make figures`).

```bash
pip install -r analysis/requirements.txt
bash analysis/run_koh.sh   <KOH trajectory folder>     # <folder>/<system>/md_trajectory.xyz
bash analysis/run_aem.sh   <folder with AEM configs>   # one JSON per λ, see aem_events/config_lambda10_example.json
bash analysis/run_mechanism.sh <KOH project folder> <AEM project folder>
```

| Folder | What it computes | Article |
|---|---|---|
| `koh_events/` | hydroxide identity, proton-transfer events, structural/vehicular/cross diffusion, transfer correlations (Stages 1–4); `definitions.py` holds all shared definitions | Figs. 2, S2, S3, S9 |
| `aem_events/` | the same quantities for the membrane, on continuously aqueous intervals | Figs. 2, 3 |
| `koh_pair_residences/` | pair residences A→B, pair displacements, f_intra and f_inter, signed pair memory, cross-term channels (KOH) | Figs. 3, 4, S6–S8 |
| `aem_pair_residences/` | pathways, confinement and cross term from the AEM pair catalogues | Figs. 3, 4, S6 |
| `mechanism/` | exit classes, uniform-choice reference, coordination classes and matched-window factors for all 12 conditions; `tests/` has unit tests | Fig. 5, S5, Table S6 |
| `distinct_oxygens.py` | distinct oxygens visited per window of transfers | Fig. S10 |

The settings used for each AEM condition are stored in
`reproduce/workflow/source_data/pair_residences/aem/*__AEM_calculator_provenance.json`.
Run the unit tests with `python analysis/mechanism/tests/test_mechanism.py`.
