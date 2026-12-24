#!/usr/bin/env bash
# Add the Hugging Face libraries to the Neuron venv of the DLAMI, with torch and every Neuron package pinned to the
# versions the DLAMI ships (constraints file), plus sacrebleu (evaluation) and pytest (CPU tests).
#   bash scripts/install_deps.sh
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
source "$ROOT/env.sh"
OUT=$GEMMA_ROOT/setup
mkdir -p "$OUT"
pip list --format=freeze 2>/dev/null > "$OUT/pip-list-before.txt"
grep -iE '^(torch|torchvision|torchaudio|numpy|nki|libneuronxla|[a-z0-9_.-]*neuron[a-z0-9_.-]*)==' \
  "$OUT/pip-list-before.txt" > "$OUT/constraints.txt"
pip install -c "$OUT/constraints.txt" "transformers==5.27.1" "accelerate==1.16.0" "sacrebleu==2.5.1" pytest
pip list --format=freeze 2>/dev/null > "$OUT/pip-list-after.txt"
CORE='^(torch|torch-neuronx|torchvision|torchaudio|numpy|nki|neuronx-cc)=='
diff <(grep -iE "$CORE" "$OUT/pip-list-before.txt") <(grep -iE "$CORE" "$OUT/pip-list-after.txt") \
  && echo "torch and Neuron packages unchanged"
