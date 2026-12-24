#!/usr/bin/env bash
# Read-only host check: instance type, Neuron devices, LNC, software versions, free disk. Last line: HOST CHECK PASS.
#   bash scripts/check_host.sh
ROOT=$(cd "$(dirname "$0")/.." && pwd)
source "$ROOT/env.sh"
fail=0
ok()  { echo "  OK    $*"; }
bad() { echo "  FAIL  $*"; fail=1; }
echo "[instance]"
TOKEN=$(curl -s -m 2 -X PUT http://169.254.169.254/latest/api/token -H "X-aws-ec2-metadata-token-ttl-seconds: 60")
itype=$(curl -s -m 2 -H "X-aws-ec2-metadata-token: $TOKEN" http://169.254.169.254/latest/meta-data/instance-type)
[ "$itype" = trn2.48xlarge ] && ok "instance type $itype" || bad "instance type '$itype' (validated on trn2.48xlarge)"
n=$(neuron-ls --json-output 2>/dev/null | python3 -c 'import sys,json; print(len(json.load(sys.stdin)))' 2>/dev/null || echo 0)
[ "$n" = 16 ] && ok "16 Neuron devices" || bad "$n Neuron devices (expected 16)"
[ "${NEURON_LOGICAL_NC_CONFIG:-}" = 2 ] && ok "NEURON_LOGICAL_NC_CONFIG=2 (64 logical cores)" || bad "NEURON_LOGICAL_NC_CONFIG is not 2"
echo "[software]"
python - <<'PY' || fail=1
from importlib.metadata import version, PackageNotFoundError
want = {"torch": "2.14.0", "torch-neuronx": "2.14.3.1", "transformers": "5.27.1", "accelerate": "1.16.0", "sacrebleu": "2.5.1"}
ok = True
for k, v in want.items():
    try:
        got = version(k)
    except PackageNotFoundError:
        got = "not installed"
    good = got.startswith(v)
    ok &= good
    print(f"  {'OK   ' if good else 'FAIL '} {k} {got} (validated: {v})")
raise SystemExit(0 if ok else 1)
PY
echo "[disk]"
free=$(df -BG --output=avail "$GEMMA_ROOT" | tail -1 | tr -dc 0-9)
[ "$free" -ge 300 ] && ok "GEMMA_ROOT=$GEMMA_ROOT: ${free} GB free" || bad "GEMMA_ROOT=$GEMMA_ROOT: ${free} GB free (need >= 300 GB)"
[ $fail = 0 ] && echo "HOST CHECK PASS" || { echo "HOST CHECK FAIL"; exit 1; }
