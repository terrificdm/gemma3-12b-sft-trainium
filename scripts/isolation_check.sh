#!/usr/bin/env bash
# Sample-isolation check on the device: a 2-layer Gemma 3 built from the 12B weights (one sliding-window layer, one
# global layer; real dimensions, compact vocabulary) in FP32. The summed loss and the gradients of real samples packed
# into 2,048-token packs (positions restarting per sample, block-diagonal causal masks, 1,024-token window on the
# local layer) must equal those of every sample computed alone, and a control without isolation must differ clearly.
#   bash scripts/isolation_check.sh [--config final|baseline]
# final (default): the attention of scripts/train.sh --config final (query-split SDPA, additive masks built on the
# device, the varlen attention backward kernel); baseline: the default SDPA attention of --config baseline.
# About 1 minute; result in $RUNS_DIR/isolation_check[-baseline]/isolation_result.json.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
source "$ROOT/env.sh"
cd "$ROOT"
CONFIG=final
[ "${1:-}" = "--config" ] && CONFIG=${2:-}
case $CONFIG in
  final) ATTN=final NAME=isolation_check ;;
  baseline) ATTN=default NAME=isolation_check-baseline ;;
  *) echo "usage: bash scripts/isolation_check.sh [--config final|baseline]"; exit 2 ;;
esac
SMALL=$MODELS_DIR/gemma-3-small-2l-iso OUT=$RUNS_DIR/$NAME
mkdir -p "$OUT"
python scripts/export_samples.py --packed "$DATA_DIR/packed" --out "$DATA_DIR/isolation_samples.jsonl"
flock "$NEURON_LOCK" env TORCH_DEVICE_BACKEND_AUTOLOAD=0 python scripts/make_small_model.py \
  --src "$MODELS_DIR/gemma-3-12b-text" --dst "$SMALL" \
  --compact_vocab_data "$DATA_DIR/isolation_samples.jsonl" --out_data "$DATA_DIR/isolation_samples_cv.jsonl"
bash trainer/run_neuron.sh trainer.isolation_check --model_dir "$SMALL" --data "$DATA_DIR/isolation_samples_cv.jsonl" \
  --output_dir "$OUT" --tp 4 --pack_len 2048 --seq_len 2048 --micro_batch 2 --no_mixed_precision \
  --tol_loss_rel 1e-5 --tol_grad_rel 1e-4 --min_grad_cos 0.999999 --attn_path $ATTN > "$LOGS_DIR/$NAME.log" 2>&1
python3 - "$OUT/isolation_result.json" <<'PY'
import json, sys
r = json.load(open(sys.argv[1]))
print(json.dumps({k: r[k] for k in ("packed_isolated", "control_not_isolated", "pass") if k in r}, indent=1))
print("ISOLATION CHECK", "PASS" if r.get("pass") else "FAIL")
sys.exit(0 if r.get("pass") else 1)
PY
