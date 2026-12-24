#!/usr/bin/env bash
# Optional: a separate CPU-only venv with LLaMA-Factory 0.9.4, to tokenize the samples with LLaMA-Factory itself
# (tokenize_lf.py) and check that scripts/prepare_data.py produces exactly the same tokens.
# Never install this into the Neuron venv.
#   bash scripts/llamafactory/setup_venv.sh [VENV_DIR]     (default $LF_VENV)
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
source "$ROOT/env.sh" >/dev/null 2>&1 || true
deactivate 2>/dev/null || true
VENV=${1:-$LF_VENV}
export PIP_CONFIG_FILE=/dev/null PIP_DISABLE_PIP_VERSION_CHECK=1
mkdir -p "$(dirname "$VENV")"
/usr/bin/python3 -m venv "$VENV"
PIP="$VENV/bin/pip"
# CPU-only torch, torchvision and torchaudio (LLaMA-Factory is only used for its template and tokenization here);
# pinned so that pip does not pull a CUDA build of torchaudio later.
"$PIP" install torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cpu
printf 'torch==2.8.0+cpu\ntorchvision==0.23.0+cpu\ntorchaudio==2.8.0+cpu\n' > "$VENV/constraints.txt"
"$PIP" install -c "$VENV/constraints.txt" llamafactory==0.9.4 transformers==4.57.1 datasets==4.0.0 accelerate==1.11.0
"$VENV/bin/python" - <<'PY'
from importlib.metadata import version
for p in ["llamafactory", "transformers", "tokenizers", "datasets", "torch"]:
    print(p, version(p))
PY
