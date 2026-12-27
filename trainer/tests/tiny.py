"""Tiny random Gemma 3 checkpoint and synthetic export data for the CPU tests.

The tiny model keeps the Gemma 3 structure (sliding + full attention layers, GQA, q/k norms, tied embedding, two RoPE
types) with small dims chosen so that TP 2/4 divides the heads and FSDP over 2/4 ranks splits the vocab unevenly.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import torch

VOCAB = 307


def tiny_config(dtype=torch.float64, vocab=VOCAB, query_pre_attn_scalar=16):
    """query_pre_attn_scalar 256: the attention scale 1/16 of the 12B model (the --attn_bwd varlen tests)."""
    from transformers import Gemma3TextConfig

    return Gemma3TextConfig(
        vocab_size=vocab, hidden_size=64, intermediate_size=128, num_hidden_layers=4, num_attention_heads=8,
        num_key_value_heads=4, head_dim=16, query_pre_attn_scalar=query_pre_attn_scalar, sliding_window=8,
        layer_types=["sliding_attention", "full_attention", "sliding_attention", "sliding_attention"],
        rope_parameters={"full_attention": {"rope_type": "linear", "factor": 8.0, "rope_theta": 1_000_000.0},
                         "sliding_attention": {"rope_type": "default", "rope_theta": 10_000.0}},
        max_position_embeddings=4096, pad_token_id=0, eos_token_id=1, bos_token_id=2, tie_word_embeddings=True,
        attention_dropout=0.0, dtype=dtype,
    )


def make_checkpoint(out_dir, dtype=torch.float64, seed=0, max_shard_size="40KB", vocab=VOCAB,
                    query_pre_attn_scalar=16):
    """Random weights (norm weights too, so every parameter matters), saved as a sharded safetensors checkpoint.
    `vocab` other than VOCAB: e.g. 308 for the vocab-parallel tests (divisible by tp 2 and 4)."""
    from transformers import Gemma3ForCausalLM

    torch.manual_seed(seed)
    model = Gemma3ForCausalLM(tiny_config(dtype, vocab, query_pre_attn_scalar)).to(dtype)
    with torch.no_grad():
        for name, p in model.named_parameters():
            std = 0.3 if "norm" in name else (0.2 if "embed" in name else 0.1)
            p.normal_(0.0, std)
    model.save_pretrained(out_dir, max_shard_size=max_shard_size)
    return Path(out_dir)


def make_export(path, n=24, seed=0, min_len=10, max_len=30):
    """Export-format jsonl: <bos> prompt (labels -100) then target tokens + <eos> + '\\n' (supervised)."""
    rng = random.Random(seed)
    with open(path, "w") as f:
        for i in range(n):
            L = rng.randint(min_len, max_len)
            n_prompt = rng.randint(3, L - 4)
            ids = [2] + [rng.randint(3, VOCAB - 1) for _ in range(L - 3)] + [1, 107 % VOCAB]
            labels = [-100] * n_prompt + ids[n_prompt:]
            f.write(json.dumps({"idx": i, "input_ids": ids, "labels": labels}) + "\n")
    return Path(path)


def knapsack_plan(lengths: list[int], capacity: int) -> list[list[int]]:
    """Longest-that-fits greedy pack composition (as scripts/prepare_data.py): repeatedly take the longest remaining
    sample that fits the remaining capacity (ties: the last such index). Gives an order unlike the file order."""
    import bisect
    import collections

    by_len = collections.defaultdict(list)
    for i, n in enumerate(lengths):
        by_len[n].append(i)
    remaining = sorted(lengths)
    plan = []
    while remaining:
        cap, pack = capacity, []
        while (j := bisect.bisect_right(remaining, cap)) > 0:
            n = remaining.pop(j - 1)
            cap -= n
            pack.append(by_len[n].pop())
        plan.append(pack)
    return plan


def write_packed(out_dir, export_path, plan: list[list[int]], pack_len: int, pad_id: int = 0, packs_per_step: int = 0):
    """Write `plan` (per pack, export line numbers in pack order) in the packed format that trainer.data.
    PackedDataset reads: input_ids/labels/position_ids/segment_ids .npy [n_packs, pack_len] int32, packs.jsonl,
    samples.jsonl, meta.json, SHA256SUMS. Sample IDs are "s-<export idx>"."""
    import hashlib

    import numpy as np

    rows = [json.loads(line) for line in Path(export_path).read_text().splitlines() if line.strip()]
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    P = len(plan)
    arr = {k: np.zeros((P, pack_len), dtype=np.int32) for k in ("input_ids", "labels", "position_ids", "segment_ids")}
    arr["input_ids"][:] = pad_id
    arr["labels"][:] = -100
    packs, samples = [], {}
    for r, members in enumerate(plan):
        col, p = 0, {"pack": r, "step": r // packs_per_step + 1 if packs_per_step else None, "ids": [],
                     "export_idx": [], "starts": [], "lengths": [], "n_tokens": 0, "n_supervised": 0}
        for k, i in enumerate(members):
            ids, lab = rows[i]["input_ids"], rows[i]["labels"]
            n = len(ids)
            if col + n > pack_len:
                raise ValueError(f"pack {r} overflows {pack_len} tokens")
            arr["input_ids"][r, col:col + n] = ids
            arr["labels"][r, col:col + n] = lab
            arr["position_ids"][r, col:col + n] = np.arange(n)
            arr["segment_ids"][r, col:col + n] = k + 1
            sup = sum(1 for y in lab[1:] if y != -100)
            sid = f"s-{rows[i]['idx']}"
            p["ids"].append(sid)
            p["export_idx"].append(int(rows[i]["idx"]))
            p["starts"].append(col)
            p["lengths"].append(n)
            p["n_tokens"] += n
            p["n_supervised"] += sup
            samples[i] = {"export_idx": int(rows[i]["idx"]), "id": sid, "pack": r, "slot": k, "start": col,
                          "target_len": sup, "length": n}
            col += n
        packs.append(p)
    for k, a in arr.items():
        np.save(out / f"{k}.npy", a)
    (out / "packs.jsonl").write_text("".join(json.dumps(p) + "\n" for p in packs))
    (out / "samples.jsonl").write_text("".join(json.dumps(samples[i]) + "\n" for i in sorted(samples)))
    (out / "meta.json").write_text(json.dumps({"shape": [P, pack_len], "dtype": "int32", "pad_id": pad_id,
                                               "ignore_index": -100, "bos_id": 2, "pack_len": pack_len,
                                               "packs_per_step": packs_per_step}, indent=2))
    names = [f"{k}.npy" for k in arr] + ["packs.jsonl", "samples.jsonl", "meta.json"]
    (out / "SHA256SUMS").write_text("".join(
        f"{hashlib.sha256((out / n).read_bytes()).hexdigest()}  {n}\n" for n in names))
    return out
