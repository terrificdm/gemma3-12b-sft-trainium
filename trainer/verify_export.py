"""Reload an exported HF checkpoint (single process, CPU) and check it.

Checks: Gemma3ForCausalLM.from_pretrained loads with no missing / unexpected keys, lm_head is tied to the embedding,
every tensor is finite. With --dcp (the resume checkpoint of the same step) every exported tensor must equal the
sharded master weights cast to the export dtype. With --data, the reloaded model also computes the token-mean loss
of the first --num_samples samples.

    python -m trainer.verify_export --export_dir $GEMMA_ROOT/runs/run1/hf --dcp $GEMMA_ROOT/runs/run1/ckpt/step_2/dcp
"""

import argparse
import json
from pathlib import Path

import torch


def dcp_model_tensors(dcp_dir, names):
    """Full tensors 'model.<name>' from a DCP checkpoint, loaded without a process group."""
    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint import FileSystemReader

    meta = FileSystemReader(str(dcp_dir)).read_metadata().state_dict_metadata
    out = {}
    for n in names:
        key = f"model.{n}"
        md = meta[key]
        out[key] = torch.empty(tuple(md.size), dtype=md.properties.dtype)
    dcp.load(out, checkpoint_id=str(dcp_dir), no_dist=True)
    return {k[len("model."):]: v for k, v in out.items()}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--export_dir", required=True)
    p.add_argument("--dcp", default=None, help="<ckpt>/step_<n>/dcp of the same training state")
    p.add_argument("--data", default=None, help="export jsonl for a forward check")
    p.add_argument("--num_samples", type=int, default=4)
    p.add_argument("--output", default=None, help="write the result JSON here")
    args = p.parse_args(argv)

    from transformers import Gemma3ForCausalLM

    model, info = Gemma3ForCausalLM.from_pretrained(args.export_dir, output_loading_info=True)
    model.eval()
    res = {
        "export_dir": args.export_dir, "dtype": str(next(model.parameters()).dtype),
        "n_params": sum(p.numel() for p in model.parameters()),
        "missing_keys": list(info["missing_keys"]), "unexpected_keys": list(info["unexpected_keys"]),
        "mismatched_keys": [str(k) for k in info.get("mismatched_keys", [])],
        "tied": model.lm_head.weight.data_ptr() == model.model.embed_tokens.weight.data_ptr(),
        "all_finite": all(torch.isfinite(p).all().item() for p in model.parameters()),
    }
    if args.dcp:
        sd = dict(model.named_parameters())
        ref = dcp_model_tensors(args.dcp, list(sd))
        diffs = {n: (sd[n].detach() != ref[n].to(sd[n].dtype)).sum().item() for n in sd}
        res["dcp_compared_tensors"] = len(diffs)
        res["dcp_mismatched_tensors"] = [n for n, d in diffs.items() if d]
    if args.data:
        from .data import attention_masks, load_export, padded_batch

        samples = load_export(args.data)[:args.num_samples]
        n = sum(s.n_supervised for s in samples)
        L = max(len(s.input_ids) for s in samples)
        b = padded_batch(samples, [1.0] * len(samples), L, model.config.pad_token_id)
        masks = attention_masks(b.segment_ids, model.config.sliding_window)
        with torch.no_grad():
            logits = model(input_ids=b.input_ids, attention_mask=masks, position_ids=b.position_ids).logits.float()
        ce = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), b.shift_labels.reshape(-1),
                                               ignore_index=-100, reduction="sum")
        res["forward_token_mean_loss"] = ce.item() / n
        res["forward_finite"] = bool(torch.isfinite(logits).all())
    res["pass"] = (not res["missing_keys"] and not res["unexpected_keys"] and not res["mismatched_keys"]
                   and res["tied"] and res["all_finite"] and not res.get("dcp_mismatched_tensors")
                   and res.get("forward_finite", True))
    text = json.dumps(res, indent=2)
    print(text)
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(text)
    return 0 if res["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
