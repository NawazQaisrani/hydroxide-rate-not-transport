#!/usr/bin/env bash
# KOH analysis chain for the six KOH solutions (1, 2, 4, 10, 18 and 25 KOH per box).
# Usage:  bash analysis/run_koh.sh <folder with one subfolder per system> [python]
#   <folder>/<system>/md_trajectory.xyz   e.g. <folder>/1koh/md_trajectory.xyz
# Results are written to ./results/ in the current directory.
# Each step reads the whole trajectory once; the densest system needs several hours
# and tens of GB of disk for the event tables. Run the steps one by one if needed.
set -euo pipefail
TRAJ=$(realpath "$1"); PY=${2:-python}
A=$(dirname "$(realpath "$0")")
export KOH_PROJECT_ROOT=$(pwd) OPENBLAS_NUM_THREADS=1
T=results/tables; P2=results/pipeline2

# 1. transfer events, transport and memory (Stage 1-4)
$PY $A/koh_events/stage1_transport.py    --root "$TRAJ" --outdir $T/stage1_transport --write-events
$PY $A/koh_events/stage1b_postprocess.py --indir $T/stage1_transport/canonical
$PY $A/koh_events/stage2_coring.py       --root "$TRAJ" --outdir $T/stage2_coring
$PY $A/koh_events/stage2b_postprocess.py --indir $T/stage2_coring/canonical --stage1 $T/stage1_transport/canonical
$PY $A/koh_events/stage3_transfer_gate.py --root "$TRAJ" --outdir $T/stage3_transfer_gate --write-events
$PY $A/koh_events/stage3b_postprocess.py --indir $T/stage3_transfer_gate/canonical
$PY $A/koh_events/stage4_relay.py        --root "$TRAJ" --outdir $T/stage4_relay
$PY $A/koh_events/stage4b_postprocess.py --indir $T/stage4_relay/canonical

# 2. pair residences (A->B pairs), pair diffusion and cross term
$PY $A/koh_pair_residences/stage7_dimer.py --stage4-dir $T/stage4_relay/canonical --outdir $T/stage7_dimer
$PY $A/koh_pair_residences/stage7b_postprocess.py --indir $T/stage7_dimer/canonical --stage1-dir $T/stage1_transport/canonical
$PY $A/koh_pair_residences/stage7c_pair_dynamics.py --indir $T/stage7_dimer/canonical --outdir $T/stage7_dimer/canonical/stage7c
$PY $A/koh_pair_residences/stage7d_postprocess.py --indir $T/stage7_dimer/canonical/stage7c
$PY $A/koh_pair_residences/M0_pair_rewards.py --root "$TRAJ"
$PY $A/koh_pair_residences/M0b_postprocess.py
$PY $A/koh_pair_residences/P2_pair_diffusion.py
$PY $A/koh_pair_residences/P2b_postprocess.py
$PY $A/koh_pair_residences/P2U_representation_invariance.py
$PY $A/koh_pair_residences/P2Ub_postprocess.py
$PY $A/koh_pair_residences/P2M_memory_mechanism.py --root "$TRAJ"
$PY $A/koh_pair_residences/P2Mb_postprocess.py --indir $P2/P2_memory_mechanism/canonical
$PY $A/koh_pair_residences/PCR_pair_cross.py --root "$TRAJ"
$PY $A/koh_pair_residences/PCRb_postprocess.py --indir $P2/PCR_pair_cross/canonical
echo "KOH analysis finished: results/"
