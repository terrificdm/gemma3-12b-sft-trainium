#!/usr/bin/env bash
# Launch a trainer entry point with one process per logical NeuronCore (64 on trn2.48xlarge, LNC=2).
#   trainer/run_neuron.sh trainer.train --model_dir $GEMMA_ROOT/models/gemma-3-12b-text \
#       --packed_data $GEMMA_ROOT/data/packed --output_dir $GEMMA_ROOT/runs/run1
#   trainer/run_neuron.sh trainer.isolation_check --model_dir ... --data ... --output_dir ...
# Only one job may use the Neuron cores at a time: the launch holds an exclusive lock (NEURON_LOCK, see env.sh).
# Environment overrides: ENV_SH (environment script), NPROC (default 64), HOST_CC (TORCH_NEURONX_ENABLE_HOST_CC, 0).
set -euo pipefail
ENV_SH=${ENV_SH:-$(cd "$(dirname "$0")/.." && pwd)/env.sh}
NPROC=${NPROC:-64}
[ -f "$ENV_SH" ] && source "$ENV_SH"
LOCK=${NEURON_LOCK:-/var/tmp/gemma3-neuron.lock}
# Runtime settings verified on trn2 for 64-rank FSDP2 / TP: all cores visible to torchrun, long timeouts because
# some ranks wait in a collective for minutes while others compile during the first step.
unset NEURON_RT_VISIBLE_CORES NEURON_RT_NUM_CORES
export NEURON_LOGICAL_NC_CONFIG=${NEURON_LOGICAL_NC_CONFIG:-2}
export TORCH_NEURONX_ENABLE_HOST_CC=${HOST_CC:-0}
export NEURON_RT_EXEC_TIMEOUT=${NEURON_RT_EXEC_TIMEOUT:-3600}
export TORCH_NEURONX_STALL_TIMEOUT=${TORCH_NEURONX_STALL_TIMEOUT:-3600}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
cd "$(dirname "$0")/.."
mkdir -p "$(dirname "$LOCK")"
module=$1
shift
exec flock "$LOCK" python -m torch.distributed.run --standalone --nproc_per_node "$NPROC" -m "$module" "$@"
