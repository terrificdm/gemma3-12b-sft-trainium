"""Write the samples of a few packs of a packed dataset as a per-sample export (JSONL {idx, input_ids, labels}).

Used by the isolation check: packs that hold a sample longer than --long tokens come first (so the 1,024-token
sliding window of the local layers really limits attention), then ordinary packs, --packs packs in total.
    python scripts/export_samples.py --packed $DATA_DIR/packed --out $DATA_DIR/isolation_samples.jsonl
"""
import argparse
import json
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--packed", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--packs", type=int, default=16)
ap.add_argument("--long", type=int, default=1100)
a = ap.parse_args()
d = Path(a.packed)
packs = [json.loads(line) for line in open(d / "packs.jsonl") if line.strip()]
ids, lab = np.load(d / "input_ids.npy", mmap_mode="r"), np.load(d / "labels.npy", mmap_mode="r")
long_ = [p for p in packs if max(p["lengths"]) > a.long]
chosen = (long_[:a.packs // 2] + [p for p in packs if max(p["lengths"]) <= a.long])[:a.packs]
n, n_long = 0, 0
with open(a.out, "w") as f:
    for p in chosen:
        for st, ln in zip(p["starts"], p["lengths"]):
            f.write(json.dumps({"idx": n, "input_ids": ids[p["pack"], st:st + ln].tolist(),
                                "labels": lab[p["pack"], st:st + ln].tolist()}) + "\n")
            n += 1
            n_long += ln > a.long
print(f"{n} samples from {len(chosen)} packs ({n_long} longer than {a.long} tokens) -> {a.out}")
if not n_long:
    print("warning: no sample is longer than the sliding window; the window is not exercised")
