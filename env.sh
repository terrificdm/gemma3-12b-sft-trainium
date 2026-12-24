# Environment for every script in this repository. Usage: source env.sh
# Everything (model, data, compile caches, runs, logs) goes under GEMMA_ROOT, by default a directory on the local
# NVMe RAID (see the README). Export GEMMA_ROOT (or any single directory variable) before sourcing to change it.
_here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export REPO_DIR=$_here
export GEMMA_ROOT=${GEMMA_ROOT:-/mnt/nvme/gemma3-sft}
export MODELS_DIR=${MODELS_DIR:-$GEMMA_ROOT/models}     # gemma-3-12b-pt (download), gemma-3-12b-text (extracted)
export DATA_DIR=${DATA_DIR:-$GEMMA_ROOT/data}           # corpus archive, samples, tokens, packed data, held-out set
export RUNS_DIR=${RUNS_DIR:-$GEMMA_ROOT/runs}           # one directory per training run (metrics, summary, exports)
export LOGS_DIR=${LOGS_DIR:-$GEMMA_ROOT/logs}
export CACHE_DIR=${CACHE_DIR:-$GEMMA_ROOT/cache}        # Neuron compile caches
export LF_VENV=${LF_VENV:-$GEMMA_ROOT/venvs/llamafactory}   # optional LLaMA-Factory venv (CPU only)
# Only one job may use the Neuron devices at a time. Every process that imports torch / torch_neuronx / transformers
# (also CPU-only ones: the Neuron venv loads torch_neuronx on import) holds this machine-wide lock.
export NEURON_LOCK=${NEURON_LOCK:-/var/tmp/gemma3-neuron.lock}

# Neuron virtual environment of the Deep Learning AMI (torch 2.14, torch-neuronx 2.14.3.1).
NEURON_VENV=${NEURON_VENV:-/opt/aws_neuronx_venv_torch_neuronx_2_14_3_1}
[ -f "$NEURON_VENV/bin/activate" ] && source "$NEURON_VENV/bin/activate"
export PATH=/opt/aws/neuron/bin:$PATH                   # neuron-ls, neuron-top, neuron-monitor

export NEURON_LOGICAL_NC_CONFIG=2                       # LNC=2: 64 logical NeuronCores, 24 GiB HBM each

# Compile caches and temporary files on the fast disk instead of the root volume.
export TORCH_NEURONX_NEFF_CACHE_DIR=$CACHE_DIR/neff
export TORCH_NEURONX_HLO_CACHE_DIR=$CACHE_DIR/hlo
export TORCH_NEURONX_NEFF_LOCAL_CACHE_DIR=$CACHE_DIR/neff_local   # holds file locks: needs a local POSIX filesystem
export TORCHINDUCTOR_CACHE_DIR=$CACHE_DIR/inductor
export TORCH_NEURONX_DEBUG_DIR=$CACHE_DIR/neuron_backend
export NKI_TRACE_CACHE_URL=$CACHE_DIR/nki_trace
export HF_HOME=${HF_HOME:-$GEMMA_ROOT/hf}
export HF_HUB_DISABLE_TELEMETRY=1
export TMPDIR=${TMPDIR:-$GEMMA_ROOT/tmp}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}
mkdir -p "$CACHE_DIR"/{neff,hlo,neff_local,inductor,neuron_backend,nki_trace} "$HF_HOME" "$TMPDIR" \
  "$MODELS_DIR" "$DATA_DIR" "$RUNS_DIR" "$LOGS_DIR" "$(dirname "$NEURON_LOCK")"
unset _here
