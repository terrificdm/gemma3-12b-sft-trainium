#!/usr/bin/env bash
# All CPU tests of the trainer (gloo, tiny random Gemma 3). Logs: $LOG_DIR (pytest.log + one log per torchrun).
#   bash trainer/tests/run_cpu_tests.sh
# Importing transformers in the Neuron venv loads torch_neuronx (via torchao), which opens /dev/neuron0, so the
# tests hold the Neuron lock although they never run anything on the device.
set -uo pipefail
ENV_SH=${ENV_SH:-$(cd "$(dirname "$0")/../.." && pwd)/env.sh}
[ -f "$ENV_SH" ] && source "$ENV_SH"
LOG_DIR=${LOG_DIR:-${GEMMA_ROOT:-/tmp}/logs/cpu_tests}
LOCK=${NEURON_LOCK:-/var/tmp/gemma3-neuron.lock}
export TORCH_DEVICE_BACKEND_AUTOLOAD=0 OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} CPU_TEST_LOG_DIR="$LOG_DIR/runs"
cd "$(dirname "$0")/../.."
mkdir -p "$LOG_DIR" "$(dirname "$LOCK")"
flock "$LOCK" python -m pytest -v -s -p no:cacheprovider trainer/tests "$@" 2>&1 | tee "$LOG_DIR/pytest.log"
exit "${PIPESTATUS[0]}"
