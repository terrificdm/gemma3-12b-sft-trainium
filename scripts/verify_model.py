"""Check a local model directory against the same revision on Hugging Face: sha256 of the LFS files, git blob sha1 of
the other files; then read every tensor header and check that the index matches the shards. Last line: RESULT PASS / FAIL.
    flock "$NEURON_LOCK" python scripts/verify_model.py <local dir> <repo> <revision>
"""
import hashlib, json, os, sys

# Reading tensor headers imports torch: the caller holds the device lock; the Neuron backend is not loaded here
os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from huggingface_hub import HfApi
from safetensors import safe_open

d, repo, rev = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
info = HfApi().model_info(repo, revision=rev, files_metadata=True)
print(f"repo {repo} revision {info.sha}")


def check(s):
    p = d / s.rfilename
    if not p.exists():
        return s.rfilename, "MISSING"
    if s.lfs:
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for b in iter(lambda: f.read(64 << 20), b""):
                h.update(b)
        return s.rfilename, "OK" if (p.stat().st_size == s.lfs.size and h.hexdigest() == s.lfs.sha256) else "MISMATCH"
    data = p.read_bytes()
    return s.rfilename, "OK" if hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest() == s.blob_id else "MISMATCH"


with ThreadPoolExecutor(8) as ex:
    rows = sorted(ex.map(check, info.siblings))
bad = [r for r in rows if r[1] != "OK"]
for name, status in rows:
    print(f"  {status:8s} {name}")
idx = json.loads((d / "model.safetensors.index.json").read_text())["weight_map"]
seen = {}
for f in sorted(set(idx.values())):
    with safe_open(str(d / f), framework="pt") as h:
        for k in h.keys():
            seen[k] = f
print(f"files: {len(rows)}, bad: {len(bad)}; tensors in shards {len(seen)}, index matches shards: {seen == idx}")
ok = not bad and seen == idx
print("RESULT", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
