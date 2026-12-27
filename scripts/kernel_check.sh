#!/usr/bin/env bash
# Device check of the varlen attention backward kernel (--attn_bwd varlen) against an FP64 reference and the default
# SDPA backward, on one logical NeuronCore with synthetic pack-like inputs of the training shape (see
# scripts/kernel_check.py). About 1 minute; result in $RUNS_DIR/kernel_check/kernel_check.json, log in
# $LOGS_DIR/kernel_check.log; ends with KERNEL CHECK PASS.
#   bash scripts/kernel_check.sh [--seeds 1,2]
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
source "$ROOT/env.sh"
cd "$ROOT"
OUT=$RUNS_DIR/kernel_check
mkdir -p "$OUT" "$LOGS_DIR"
unset NEURON_RT_NUM_CORES
export NEURON_RT_VISIBLE_CORES=0 TORCH_NEURONX_ENABLE_HOST_CC=0
flock "$NEURON_LOCK" python scripts/kernel_check.py --out "$OUT/kernel_check.json" "$@" 2>&1 | tee "$LOGS_DIR/kernel_check.log"
