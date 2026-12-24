#!/usr/bin/env bash
# Download google/gemma-3-12b-pt at a pinned revision and verify every file against Hugging Face.
# Gemma is gated: accept the license on the model page first, then pass a read token in HF_TOKEN
# (for example: read -rs HF_TOKEN && export HF_TOKEN; never put it in a file or in the shell history).
#   bash scripts/download_model.sh
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
source "$ROOT/env.sh"
: "${HF_TOKEN:?set HF_TOKEN (see the header of this script)}"
REPO=google/gemma-3-12b-pt
REV=295efb63d01a7017928f273a94ebb86105c9526f
DST=$MODELS_DIR/gemma-3-12b-pt
hf download "$REPO" --revision "$REV" --local-dir "$DST" 2>&1 | tail -3
flock "$NEURON_LOCK" python "$ROOT/scripts/verify_model.py" "$DST" "$REPO" "$REV"
