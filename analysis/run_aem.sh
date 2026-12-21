#!/usr/bin/env bash
# AEM analysis chain for the six hydration levels (lambda = 5, 10, 12, 15, 20, 50) at 350 K.
# Usage:  bash analysis/run_aem.sh <config folder> [python]
#   <config folder> holds one JSON file per hydration level, written like
#   aem_events/config_lambda10_example.json (trajectory, cell file and output folder).
# The exact settings used for the paper are stored in
#   reproduce/workflow/source_data/pair_residences/aem/*__AEM_calculator_provenance.json ("config").
set -euo pipefail
CFG=$(realpath "$1"); PY=${2:-python}
A=$(dirname "$(realpath "$0")")
export OPENBLAS_NUM_THREADS=1
for c in "$CFG"/*.json; do
  $PY $A/aem_events/AEM_master_calculator.py  --config "$c"
  $PY $A/aem_events/AEM_master_postprocess.py --config "$c"
done
# pair-level tables (pathways, confinement, cross term); RAW = folder with the pair catalogues,
# SUMMARY = folder with the calculator output (the output_root of each config, one level up)
RAW=${RAW:-results/AEM_pair_catalogues}; SUMMARY=${SUMMARY:-results/AEM}
$PY $A/aem_pair_residences/derive_aem_pathways.py    --raw-root "$RAW" --output-dir results/aem_pair_tables
$PY $A/aem_pair_residences/derive_aem_confinement.py --raw-root "$RAW" --summary-root "$SUMMARY" --output-dir results/aem_pair_tables
$PY $A/aem_pair_residences/derive_aem_cross_term.py  --raw-root "$RAW" --summary-root "$SUMMARY" --output-dir results/aem_pair_tables
echo "AEM analysis finished: results/"
