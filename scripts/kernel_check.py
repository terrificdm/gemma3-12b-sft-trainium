"""Device check of the varlen attention backward kernel (--attn_bwd varlen) on one logical NeuronCore.

The trainer's attention entry (trainer.attention.sdpa_qsplit_forward with the forward cache, as in --config final)
runs on the same inputs twice: with the varlen backward kernel (trainer/varlen_attn.py) and with the default SDPA
backward. Shapes are those of one TP rank of Gemma 3 12B at the training micro-batch: 7 rows x 2,048 tokens, 4 query
heads, 2 KV heads, head dim 256, bf16. The rows are synthetic packed rows: a first sample of 1,105-1,597 tokens, then
samples of 5-300 tokens until the next one does not fit, then padding (2 to 9 samples per row with the default seeds);
both mask kinds (full causal and the 1,024-token sliding window) are checked. Reference: dense attention with the
trainer's masks (trainer.data.attention_masks) in float64 on the CPU, from the same bf16 inputs.

Pass: every output is finite; for dq, dk and dv the kernel's relative L2 error against the reference is at most 1.1 x
that of the SDPA backward; a second call of the kernel path gives bitwise the same gradients.

    bash scripts/kernel_check.sh       (wraps this script: one NeuronCore, the Neuron lock)
"""

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

import torch
import torch_neuronx  # noqa: F401  (registers the neuron device)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from trainer import attention as A  # noqa: E402
from trainer import varlen_attn as V  # noqa: E402
from trainer.data import attention_masks, qsplit_bias_masks  # noqa: E402

B, L, HQ, HKV, D = 7, 2048, 4, 2, 256
WINDOW = 1024
LIMIT = 1.1
GRADS = ("dq", "dk", "dv")


class AttnModule:
    """The attributes the attention entry reads from the HF attention module (trainer.model.build_model sets them)."""

    def __init__(self, varlen):
        self.num_key_value_groups = HQ // HKV
        self.attn_recompute_cache = True
        if varlen:
            self.attn_bwd = "varlen"
        self._attn_cache = []
        self._attn_bufs = []


def synthetic_rows(seed):
    """Segment ids [B, L] (int64) of B pack-like rows (every sample and the padding is one contiguous run) and the
    number of samples per row."""
    rng = random.Random(seed)
    seg = torch.empty(B, L, dtype=torch.int64)
    n_samples = []
    for r in range(B):
        row = [rng.randint(L * 54 // 100, L * 78 // 100)]
        while (n := rng.randint(5, 300)) + sum(row) <= L:
            row.append(n)
        n_samples.append(len(row))
        if sum(row) < L:
            row.append(L - sum(row))  # padding: one more run
        pos = 0
        for i, n in enumerate(row):
            seg[r, pos:pos + n] = i
            pos += n
    return seg, n_samples


def inputs(seed):
    """bf16 q, k, v, dout [B, H, L, d] on the CPU (q, k = 1.5 N(0, 1); v, dout = N(0, 1))."""
    g = torch.Generator().manual_seed(seed)
    q = (1.5 * torch.randn(B, HQ, L, D, generator=g)).bfloat16()
    k = (1.5 * torch.randn(B, HKV, L, D, generator=g)).bfloat16()
    v = torch.randn(B, HKV, L, D, generator=g).bfloat16()
    dout = torch.randn(B, HQ, L, D, generator=g).bfloat16()
    return q, k, v, dout


def run_entry(q, k, v, dout, seg, layer_type, varlen, dev):
    """One forward and backward of the attention entry on the device -> CPU out, dq [B, Hq, L, d], dk, dv [B, Hkv,
    L, d]. q, k, v are passed as x.transpose(1, 2) of contiguous [B, L, H, d] leaves, as on the training path."""
    leaves = [x.transpose(1, 2).contiguous().to(dev).requires_grad_(True) for x in (q, k, v)]
    qm = qsplit_bias_masks(seg.to(dev), WINDOW, q.dtype)
    mask = V.mask_pairs(qm, V.build_bounds(seg, WINDOW, q.dtype), seg)[layer_type] if varlen else qm[layer_type]
    mod = AttnModule(varlen)
    out, _ = A.sdpa_qsplit_forward(mod, *(x.transpose(1, 2) for x in leaves), mask, dropout=0.0, scaling=V.SCALE,
                                   sliding_window=None)
    grads = torch.autograd.grad(out, leaves, dout.transpose(1, 2).contiguous().to(dev))
    res = {"out": out.detach().transpose(1, 2).cpu()}
    res.update({n: g.transpose(1, 2).cpu() for n, g in zip(GRADS, grads)})
    return res


def reference64(q, k, v, dout, mask):
    """Dense FP64 attention (mask [B, 1, L, L] bool, GQA by repeating the KV heads) and its gradients, on the CPU."""
    q, k, v = (x.double().requires_grad_(True) for x in (q, k, v))
    rep = HQ // HKV
    kk, vv = k.repeat_interleave(rep, dim=1), v.repeat_interleave(rep, dim=1)
    s = (q @ kk.transpose(-1, -2)) * V.SCALE
    out = torch.softmax(s.masked_fill(~mask, float("-inf")), dim=-1) @ vv
    dq, dk, dv = torch.autograd.grad(out, (q, k, v), dout.double())
    return {"out": out.detach(), "dq": dq, "dk": dk, "dv": dv}


def rel_l2(x, ref):
    return float((x.double() - ref).norm() / ref.norm())


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True, help="result JSON")
    ap.add_argument("--seeds", default="1,2", help="layout / input seeds")
    ap.add_argument("--threads", type=int, default=min(32, os.cpu_count() or 1), help="CPU threads (reference)")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    dev = torch.device("neuron")
    t0 = time.time()
    cases, ok = [], True
    for seed in (int(s) for s in a.seeds.split(",")):
        seg, n_samples = synthetic_rows(seed)
        q, k, v, dout = inputs(seed)
        dense = attention_masks(seg, WINDOW)
        for layer_type in ("full_attention", "sliding_attention"):
            t = time.time()
            kern = run_entry(q, k, v, dout, seg, layer_type, True, dev)
            kern2 = run_entry(q, k, v, dout, seg, layer_type, True, dev)
            sdpa = run_entry(q, k, v, dout, seg, layer_type, False, dev)
            ref = reference64(q, k, v, dout, dense[layer_type])
            c = {"seed": seed, "mask": layer_type, "samples_per_row": n_samples,
                 "finite": all(bool(torch.isfinite(x).all()) for r in (kern, sdpa) for x in r.values()),
                 "repeat_bitwise": all(torch.equal(kern[n], kern2[n]) for n in GRADS),
                 "out_equal_paths": torch.equal(kern["out"], sdpa["out"]),
                 "rel_l2_kernel": {n: rel_l2(kern[n], ref[n]) for n in ("out", *GRADS)},
                 "rel_l2_sdpa": {n: rel_l2(sdpa[n], ref[n]) for n in ("out", *GRADS)}}
            c["ratio"] = {n: c["rel_l2_kernel"][n] / c["rel_l2_sdpa"][n] for n in GRADS}
            c["pass"] = c["finite"] and c["repeat_bitwise"] and all(r <= LIMIT for r in c["ratio"].values())
            c["seconds"] = round(time.time() - t, 1)
            ok &= c["pass"]
            cases.append(c)
            print(f"seed {seed} {layer_type:17s} rel L2 kernel / SDPA: "
                  + "  ".join(f"{n} {c['rel_l2_kernel'][n]:.4e} / {c['rel_l2_sdpa'][n]:.4e}" for n in GRADS)
                  + f"  ratio max {max(c['ratio'].values()):.3f}  repeat bitwise {c['repeat_bitwise']}"
                  + f"  finite {c['finite']}  -> {'PASS' if c['pass'] else 'FAIL'}", flush=True)
    result = {"pass": ok, "limit_ratio": LIMIT, "shape": {"B": B, "L": L, "Hq": HQ, "Hkv": HKV, "d": D},
              "dtype": "bfloat16", "window": WINDOW, "scale": V.SCALE, "cases": cases,
              "seconds": round(time.time() - t0, 1), "torch": torch.__version__,
              "torch_neuronx": getattr(torch_neuronx, "__version__", "unknown")}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(result, indent=1))
    print("KERNEL CHECK", "PASS" if ok else "FAIL", f"({len(cases)} cases, {result['seconds']:.0f} s)")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
