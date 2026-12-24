"""Build a small Gemma 3 text checkpoint from the extracted 12B text checkpoint (for the isolation check).

Real dimensions, real vocabulary and real pretrained weights, but only a few decoder layers. By default the layers
4 and 5 of the 12B model are kept as layers 0 and 1: one sliding-attention and one full-attention layer, so both
mask types are exercised. Only the needed tensors are read.
    python scripts/make_small_model.py --src $MODELS_DIR/gemma-3-12b-text --dst $MODELS_DIR/gemma-3-small-2l
"""
import argparse
import json
import shutil
from pathlib import Path

from safetensors import safe_open
from safetensors.torch import save_file


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--src", required=True)
    p.add_argument("--dst", required=True)
    p.add_argument("--layers", default="4,5", help="source layer indices that become layers 0,1,...")
    p.add_argument("--compact_vocab_data", default=None,
                   help="export jsonl: keep only the embedding rows of the token ids used there (plus ids 0..9) and "
                        "write the remapped data to --out_data. The small vocabulary lets the model fit on one core.")
    p.add_argument("--out_data", default=None)
    a = p.parse_args()
    src, dst = Path(a.src), Path(a.dst)
    keep = [int(x) for x in a.layers.split(",")]
    cfg = json.loads((src / "config.json").read_text())
    wm = json.loads((src / "model.safetensors.index.json").read_text())["weight_map"]
    new = {}
    for key, fname in wm.items():
        if key.startswith("model.layers."):
            li = int(key.split(".")[2])
            if li not in keep:
                continue
            nkey = key.replace(f"model.layers.{li}.", f"model.layers.{keep.index(li)}.", 1)
        else:
            nkey = key
        new[nkey] = (key, fname)
    tensors = {}
    for nkey, (key, fname) in new.items():
        with safe_open(str(src / fname), "pt") as f:
            tensors[nkey] = f.get_tensor(key).contiguous()
    if a.compact_vocab_data:
        import torch

        rows = [json.loads(l) for l in open(a.compact_vocab_data)]
        used = sorted({t for r in rows for t in r["input_ids"]} | set(range(10)))
        V = -(-len(used) // 64) * 64  # pad to a multiple of 64 (unused rows are copies of row 0, never referenced)
        remap = {t: i for i, t in enumerate(used)}
        emb = tensors["model.embed_tokens.weight"]
        tensors["model.embed_tokens.weight"] = torch.cat(
            [emb[used], emb[:1].expand(V - len(used), -1)]).contiguous()
        cfg["vocab_size"] = V
        with open(a.out_data, "w") as f:
            for r in rows:
                r["input_ids"] = [remap[t] for t in r["input_ids"]]
                r["labels"] = [t if t == -100 else remap[t] for t in r["labels"]]
                f.write(json.dumps(r) + "\n")
        print(f"compact vocab: {len(used)} used ids -> vocab_size {V}; data written to {a.out_data}")
    cfg["num_hidden_layers"] = len(keep)
    cfg["layer_types"] = [cfg["layer_types"][i] for i in keep]
    dst.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(dst / "model.safetensors"), metadata={"format": "pt"})
    (dst / "config.json").write_text(json.dumps(cfg, indent=2))
    for f in src.iterdir():
        if f.name.startswith("tokenizer") or f.name in ("special_tokens_map.json", "added_tokens.json",
                                                        "generation_config.json"):
            shutil.copy2(f, dst / f.name)
    n = sum(t.numel() for t in tensors.values())
    print(f"wrote {dst}: {len(tensors)} tensors, {n / 1e9:.3f}B params, layer_types {cfg['layer_types']}")


if __name__ == "__main__":
    main()
