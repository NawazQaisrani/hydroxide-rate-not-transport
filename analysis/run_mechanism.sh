#!/usr/bin/env bash
# Per-block mechanism analysis (pair residences, exit classes, uniform-choice reference,
# f_intra, f_inter, f_eff) for 6 KOH and 6 AEM conditions. Needs the outputs of
# run_koh.sh (Stage 3 events) and run_aem.sh.
# Usage:  bash analysis/run_mechanism.sh <KOH project folder> <AEM project folder> [python]
set -euo pipefail
KOH=$(realpath "$1"); AEM=$(realpath "$2"); PY=${3:-python}
A=$(dirname "$(realpath "$0")")/mechanism
export OPENBLAS_NUM_THREADS=1
OUT=results/mechanism; mkdir -p $OUT
$PY $A/prepare.py --koh-root "$KOH" --aem-root "$AEM" --output $OUT/manifest.json
for c in 1koh 2koh 4koh 10koh 18koh 25koh AEM_T350K_lambda5 AEM_T350K_lambda10 AEM_T350K_lambda12 \
         AEM_T350K_lambda15 AEM_T350K_lambda20 AEM_T350K_lambda50; do
  D=$OUT/$c
  $PY $A/calculate.py --manifest $OUT/manifest.json --condition $c --out $D/geometry
  $PY $A/validate.py --input $D/geometry
  $PY $A/analyse.py --input $D/geometry --out $D/analysis
  $PY $A/matched_reference.py --input $D/geometry --out $D/matched
  $PY $A/combine_transport.py --input $D
done
$PY $A/collect.py --manifest $OUT/manifest.json --results $OUT --out $OUT/summary
echo "Mechanism tables in $OUT/summary"
