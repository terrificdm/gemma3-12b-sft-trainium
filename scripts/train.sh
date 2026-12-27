#!/usr/bin/env bash
# One training run of Gemma 3 12B (text) full-parameter SFT on one trn2.48xlarge.
#   bash scripts/train.sh [options] [-- extra trainer.train flags]
# Options:
#   --name NAME        run name (default: final-<time>); output in $RUNS_DIR/NAME, log in $LOGS_DIR/NAME.log
#   --config CONFIG    final (default): the tuned configuration; baseline: the untuned one (same math, for comparison)
#   --steps N          number of optimizer steps (default -1 = one full epoch, the last step may be partial)
#   --data DIR         packed dataset (default $DATA_DIR/packed, from scripts/prepare_data.py)
#   --model DIR        text checkpoint (default $MODELS_DIR/gemma-3-12b-text)
#   --cache DIR        compile cache directory (default $CACHE_DIR; a new empty directory = cold start)
#   --export           at the end, write the trained weights as a HF checkpoint to $RUNS_DIR/NAME/hf
# Both configurations: 64 ranks (mesh 16 dp_shard x 4 tp), 112 packs x 2,048 tokens per step, BF16 compute with fp32
# master weights and AdamW states, AdamW lr 1e-5 constant, betas (0.9, 0.999), eps 1e-8, weight decay 0.1 (not on
# norms and biases), gradient clipping 1.0, seed 42, loss = mean over all supervised tokens of the step.
# Writes launch_info.txt, metrics.jsonl (one line per step), summary.json and, next to the log, <name>.monitor.jsonl
# (device memory per logical NeuronCore, sampled every second by neuron-monitor). Holds the Neuron lock for the whole run.
set -uo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
source "$ROOT/env.sh"
cd "$ROOT"
CONFIG=final NAME="" STEPS=-1 DATA=$DATA_DIR/packed MODEL=$MODELS_DIR/gemma-3-12b-text CACHE="" EXPORT=0 EXTRA=()
while [ $# -gt 0 ]; do
  case $1 in
    --name) NAME=$2; shift 2 ;;
    --config) CONFIG=$2; shift 2 ;;
    --steps) STEPS=$2; shift 2 ;;
    --data) DATA=$2; shift 2 ;;
    --model) MODEL=$2; shift 2 ;;
    --cache) CACHE=$2; shift 2 ;;
    --export) EXPORT=1; shift ;;
    --) shift; EXTRA=("$@"); break ;;
    *) echo "unknown option $1 (see the header of $0)"; exit 2 ;;
  esac
done
NAME=${NAME:-$CONFIG-$(date -u +%Y%m%d-%H%M%S)}
OUT=$RUNS_DIR/$NAME LOG=$LOGS_DIR/$NAME.log
if [ -e "$OUT/metrics.jsonl" ] || [ -e "$LOG" ]; then echo "$OUT or $LOG exists; choose another --name"; exit 2; fi
for f in "$MODEL/config.json" "$DATA/meta.json"; do [ -f "$f" ] || { echo "missing $f"; exit 2; }; done

COMMON=(--model_dir "$MODEL" --packed_data "$DATA" --tp 4 --global_batch 112 --loss_norm token --seed 42
        --max_steps "$STEPS" --output_dir "$OUT")
case $CONFIG in
  final)
    # Tuned options, see docs/configuration.md. The allocator setting keeps device memory from growing over the run.
    ALLOC=kMaxSplitSizeBytes=16777216,kMediumSegmentSize=16777216
    TUNED=(--micro_batch 7 --root_rs_buffer persistent --sequence_parallel 1 --compile_layers norm2,qk,act2
           --adamw_impl foreach --loss_chunk 512 --vocab_parallel 1 --grad_post_impl foreach --sdpa_qsplit 1
           --layer_reshard_keep 48 --prefetch_batch 1
           --loss_supervised_only 1 --fb_sync 0 --attn_recompute_cache 1 --masks_on_device 1 --compile_loss 1
           --attn_bwd varlen --gc_mode freeze --act_ckpt_skip 2) ;;
  baseline)
    ALLOC=""
    TUNED=(--micro_batch 1) ;;
  *) echo "--config must be final or baseline"; exit 2 ;;
esac
[ "$EXPORT" = 1 ] && TUNED+=(--export_hf "$OUT/hf")
ARGS=("${COMMON[@]}" "${TUNED[@]}" "${EXTRA[@]}")

mkdir -p "$OUT" "$(dirname "$LOG")"
unset NEURON_RT_VISIBLE_CORES NEURON_RT_NUM_CORES TORCH_NEURONX_SEGMENT_ALLOCATOR_CONFIG
[ -n "$ALLOC" ] && export TORCH_NEURONX_SEGMENT_ALLOCATOR_CONFIG=$ALLOC
# 64-rank FSDP2 / TP: all cores visible to torchrun; long timeouts because some ranks wait in a collective for
# minutes while others compile during the first step.
export TORCH_NEURONX_ENABLE_HOST_CC=0 NEURON_RT_EXEC_TIMEOUT=3600 TORCH_NEURONX_STALL_TIMEOUT=3600 OMP_NUM_THREADS=1
if [ -n "$CACHE" ]; then
  export TORCH_NEURONX_NEFF_CACHE_DIR=$CACHE/neff TORCH_NEURONX_HLO_CACHE_DIR=$CACHE/hlo \
    TORCH_NEURONX_NEFF_LOCAL_CACHE_DIR=$CACHE/neff_local TORCHINDUCTOR_CACHE_DIR=$CACHE/inductor \
    NKI_TRACE_CACHE_URL=$CACHE/nki_trace TORCH_NEURONX_DEBUG_DIR=$CACHE/neuron_backend
  mkdir -p "$CACHE"/{neff,hlo,neff_local,inductor,nki_trace,neuron_backend}
fi
{ echo "commit=$(git -C "$ROOT" rev-parse HEAD 2>/dev/null || echo unknown)"; echo "config=$CONFIG"
  echo "data=$DATA"; echo "data_sha256sums=$(sha256sum "$DATA/SHA256SUMS" | cut -d' ' -f1)"
  echo "cache=$(dirname "$TORCH_NEURONX_NEFF_CACHE_DIR")"; echo "alloc_config=${TORCH_NEURONX_SEGMENT_ALLOCATOR_CONFIG:-}"
  echo "args=${ARGS[*]}"; } > "$OUT/launch_info.txt"
MONCFG=$OUT/neuron_monitor.json
echo '{"period": "1s", "neuron_runtimes": [{"tag_filter": ".*", "metrics": [{"type": "memory_used"}]}]}' > "$MONCFG"
echo "run $NAME ($CONFIG): log $LOG"
ROOT=$ROOT OUT=$OUT MON=${LOG%.log}.monitor.jsonl MONCFG=$MONCFG PY=$(command -v python) flock "$NEURON_LOCK" bash -c '
  neuron-monitor -c "$MONCFG" 2>/dev/null | python3 -u "$ROOT/scripts/monitor_memory.py" > "$MON" & mon=$!
  "$PY" -m torch.distributed.run --standalone --nproc_per_node 64 -m trainer.train "$@"
  rc=$?
  kill $mon 2>/dev/null; wait $mon 2>/dev/null
  exit $rc' _ "${ARGS[@]}" > "$LOG" 2>&1
rc=$?
echo "exit $rc: $OUT"
[ $rc = 0 ] && python3 "$ROOT/scripts/run_report.py" "$OUT" --monitor "${LOG%.log}.monitor.jsonl" | tee "$OUT/report.md"
exit $rc
