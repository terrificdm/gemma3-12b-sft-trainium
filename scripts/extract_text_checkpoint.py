#!/usr/bin/env python
"""Extract the text-only checkpoint (HF Gemma3ForCausalLM) from the multimodal Gemma 3 checkpoint.

Keeps the language_model.model.* tensors, renamed to model.* (lm_head is tied to the embedding and not saved
separately), builds a Gemma3ForCausalLM from the text_config of the original config, loads strictly, saves with
save_pretrained and copies the tokenizer files. The vision tower and the projector are dropped.

    source env.sh
    python scripts/extract_text_checkpoint.py --src $MODELS_DIR/gemma-3-12b-pt --dst $MODELS_DIR/gemma-3-12b-text
"""
import argparse, glob, json, os, shutil, sys

import torch
from safetensors import safe_open
from transformers import AutoConfig, Gemma3ForCausalLM

PREFIX = "language_model.model."
TOKENIZER_FILES = ["tokenizer.json", "tokenizer.model", "tokenizer_config.json",
                   "special_tokens_map.json", "added_tokens.json", "generation_config.json"]


def main():
    ap = argparse.ArgumentParser()
    models = os.environ.get("MODELS_DIR", "models")
    ap.add_argument("--src", default=os.path.join(models, "gemma-3-12b-pt"))
    ap.add_argument("--dst", default=os.path.join(models, "gemma-3-12b-text"))
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float32"])
    args = ap.parse_args()
    dtype = getattr(torch, args.dtype)

    cfg = AutoConfig.from_pretrained(args.src).text_config
    cfg.architectures = ["Gemma3ForCausalLM"]
    cfg.dtype = dtype

    state, dropped = {}, {}
    for shard in sorted(glob.glob(os.path.join(args.src, "*.safetensors"))):
        with safe_open(shard, framework="pt") as f:
            for k in f.keys():
                if k.startswith(PREFIX):
                    state["model." + k[len(PREFIX):]] = f.get_tensor(k).to(dtype)
                else:
                    top = ".".join(k.split(".")[:1])
                    dropped[top] = dropped.get(top, 0) + 1
    print(f"kept {len(state)} text tensors; dropped {dropped}")

    with torch.device("meta"):
        model = Gemma3ForCausalLM(cfg)
    expected = {k for k in model.state_dict() if k != "lm_head.weight"}  # lm_head is tied to embed_tokens
    missing, extra = expected - set(state), set(state) - expected
    if missing or extra:
        sys.exit(f"key mismatch: missing={sorted(missing)[:5]} extra={sorted(extra)[:5]}")
    model.load_state_dict(state, strict=False, assign=True)
    model.tie_weights()
    assert model.lm_head.weight.data_ptr() == model.model.embed_tokens.weight.data_ptr(), "lm_head is not tied to the embedding"

    os.makedirs(args.dst, exist_ok=True)
    model.save_pretrained(args.dst, safe_serialization=True, max_shard_size="5GB")
    for fn in TOKENIZER_FILES:
        p = os.path.join(args.src, fn)
        if os.path.exists(p) and fn != "generation_config.json":
            shutil.copy(p, args.dst)
    n = sum(v.numel() for v in state.values())
    json.dump({"src": args.src, "dtype": args.dtype, "text_tensors": len(state), "text_params": n,
               "dropped_tensors": dropped}, open(os.path.join(args.dst, "extract_info.json"), "w"), indent=1)
    print(f"saved to {args.dst}: {n/1e9:.3f}B params")


if __name__ == "__main__":
    main()
