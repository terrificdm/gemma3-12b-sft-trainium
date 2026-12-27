"""Sample-isolation check: packed vs per-sample loss sums and gradients, plus a non-isolated control.

All samples of the export are packed in file order into `pack_len`-token packs. Three passes over the same model
(no optimizer step), each giving the summed token loss over all supervised tokens and its gradient:
  per_sample : every sample alone, right-padded to seq_len (reference)
  packed     : packs with isolation (positions restart at 0 per sample, block-diagonal causal masks, sliding layers
               also limited to the window)
  control    : the same packs without isolation (one causal mask over the whole pack, positions 0..pack_len-1)
Pass: packed matches per_sample within the tolerances, and control differs clearly.

--attn_path final runs the three passes with the attention of scripts/train.sh --config final: query-split SDPA with
the forward cache, the additive masks built on the device, and the varlen attention backward (the NKI kernel on
Neuron, its reference backward on the CPU), with the masks built as trainer.train builds them. The default is the
trainer's default SDPA attention with bool masks.

    torchrun --nproc_per_node 64 -m trainer.isolation_check --model_dir ... --data ... --output_dir ...
"""

import time

T_START = time.time()

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
from pathlib import Path  # noqa: E402

import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402

from .data import (Sample, attention_masks, load_export, pack_samples, packed_batch, padded_batch,  # noqa: E402
                   qsplit_bias_masks)
from .dist_utils import device_sync, init_distributed, make_mesh, sync_tp_replicated_grads  # noqa: E402
from .model import build_model, is_tp_replicated, load_config, load_weights  # noqa: E402
from .train import DTYPES, log, versions  # noqa: E402


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model_dir", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--device", default="neuron", choices=["neuron", "cpu"])
    p.add_argument("--tp", type=int, default=4)
    p.add_argument("--no_fsdp", action="store_true")
    p.add_argument("--pack_len", type=int, default=2048)
    p.add_argument("--seq_len", type=int, default=128, help="per-sample pass: right-pad length")
    p.add_argument("--micro_batch", type=int, default=7, help="per-sample pass: rows per forward")
    p.add_argument("--num_samples", type=int, default=-1, help="-1: all samples of the export")
    p.add_argument("--loss_chunk", type=int, default=256)
    p.add_argument("--master_dtype", default="fp32", choices=["fp32", "fp64"])
    p.add_argument("--no_mixed_precision", action="store_true")
    p.add_argument("--attn", default="sdpa", choices=["sdpa", "eager"])
    p.add_argument("--no_act_ckpt", action="store_true")
    p.add_argument("--attn_path", default="default", choices=["default", "final"],
                   help="final: the attention of --config final (sdpa_qsplit with the forward cache, additive masks "
                        "built on the device, the varlen attention backward); default: the default SDPA path")
    p.add_argument("--tol_loss_rel", type=float, default=5e-3, help="packed vs per_sample: max |rel diff| loss sum")
    p.add_argument("--tol_grad_rel", type=float, default=5e-2, help="packed vs per_sample: max ||dg|| / ||g||")
    p.add_argument("--min_grad_cos", type=float, default=0.999, help="packed vs per_sample: min cosine")
    p.add_argument("--control_factor", type=float, default=10.0,
                   help="control must differ by >= factor x the packed differences (loss and grad)")
    p.add_argument("--control_min_loss_rel", type=float, default=1e-3, help="control: min |rel diff| of loss sum")
    p.add_argument("--control_min_grad_rel", type=float, default=1e-2, help="control: min ||dg|| / ||g||")
    p.add_argument("--pg_timeout_min", type=int, default=120)
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.attn_path == "final" and args.attn != "sdpa":
        raise ValueError("--attn_path final needs --attn sdpa")
    device, _ = init_distributed(args.device, args.pg_timeout_min)
    world = dist.get_world_size()
    use_fsdp = not args.no_fsdp
    tp = args.tp if use_fsdp else 1
    dp = world // tp
    mesh = make_mesh(device.type, dp, tp)
    dp_rank = mesh["dp_shard"].get_local_rank()
    master_dtype = DTYPES[args.master_dtype]
    mixed = use_fsdp and not args.no_mixed_precision
    compute_dtype = torch.bfloat16 if mixed else master_dtype
    acc_dtype = torch.float32 if device.type == "neuron" else master_dtype
    mask_dtype = torch.bool if args.attn == "sdpa" else compute_dtype
    final_attn = args.attn_path == "final"
    model_kw = dict(sdpa_qsplit=True, attn_recompute_cache=True, attn_bwd="varlen") if final_attn else {}

    config = load_config(args.model_dir, args.attn)
    model = build_model(config, mesh, master_dtype=master_dtype, mixed_precision=mixed, act_ckpt=not args.no_act_ckpt,
                        loss_chunk=args.loss_chunk, use_fsdp=use_fsdp, device=device, **model_kw)
    load_weights(model, args.model_dir, mesh, use_fsdp, config)
    samples = load_export(args.data)
    if args.num_samples > 0:
        samples = samples[:args.num_samples]
    packs = pack_samples(samples, args.pack_len)
    pad = config.pad_token_id
    dummy = Sample(-1, [pad], [-100])  # fills ranks / micro-batches that run out of data: no loss, no gradient
    log(f"{len(samples)} samples -> {len(packs)} packs of {args.pack_len} "
        f"(tokens per pack {[sum(len(s.input_ids) for s in p) for p in packs]}); world {world} = {dp} x {tp}")

    # Same static shapes on every rank: packs i, i + dp, ... go to DP rank i % dp; per-sample work is split in
    # contiguous slices of ceil(n / dp) samples, cut into micro-batches.
    n_pk = math.ceil(len(packs) / dp)
    my_packs = [packs[i] if i < len(packs) else [dummy] for i in range(dp_rank, n_pk * dp, dp)]
    per = math.ceil(len(samples) / dp)
    per = math.ceil(per / args.micro_batch) * args.micro_batch
    my_samples = [samples[i] if i < len(samples) else dummy for i in range(dp_rank * per, (dp_rank + 1) * per)]

    def masks_of(b):
        if final_attn:  # as trainer.train with --masks_on_device 1 --attn_bwd varlen
            from .varlen_attn import build_bounds, mask_pairs

            bounds = build_bounds(b.segment_ids, config.sliding_window, compute_dtype)
            qsplit = qsplit_bias_masks(b.segment_ids.to(device), config.sliding_window, compute_dtype)
            return mask_pairs(qsplit, bounds, b.segment_ids)
        return {k: v.to(device) for k, v in attention_masks(b.segment_ids, config.sliding_window, mask_dtype).items()}

    def run(batches):
        model.zero_grad(set_to_none=True)
        acc = torch.zeros(2, dtype=acc_dtype, device=device)
        for b in batches:
            out = model(input_ids=b.input_ids.to(device), attention_mask=masks_of(b),
                        position_ids=b.position_ids.to(device), shift_labels=b.shift_labels.to(device),
                        loss_weights=b.loss_weights.to(device=device, dtype=acc_dtype))
            (out[0] * dp).backward()  # weights are 1: out[0] is the loss sum; undo FSDP's mean over dp
            acc += out.detach().to(acc_dtype)
        if use_fsdp:
            sync_tp_replicated_grads(model, mesh)
            dist.all_reduce(acc, group=mesh["dp_shard"].get_group())
        device_sync(device)
        return acc[0].item()

    def local_grads():
        from torch.distributed.tensor import DTensor

        out = []
        for p in model.parameters():
            g = p.grad.to_local() if isinstance(p.grad, DTensor) else p.grad
            out.append((g.detach().to(acc_dtype).clone(), 1.0 / tp if (use_fsdp and is_tp_replicated(p)) else 1.0))
        return out

    def compare(ref, cur):
        """Global ||cur - ref||, ||ref||, ||cur||, <ref, cur>, max |cur - ref| over all parameters."""
        s = torch.zeros(4, dtype=acc_dtype, device=device)
        mx = torch.zeros(1, dtype=acc_dtype, device=device)
        for (r, w), (c, _) in zip(ref, cur):
            d = c - r
            s += w * torch.stack([d.pow(2).sum(), r.pow(2).sum(), c.pow(2).sum(), (r * c).sum()])
            if d.numel():
                mx = torch.maximum(mx, d.abs().max().reshape(1))
        if use_fsdp:
            dist.all_reduce(s)
            dist.all_reduce(mx, op=dist.ReduceOp.MAX)
        d2, r2, c2, rc = s.tolist()
        return {"grad_rel_l2": math.sqrt(d2 / r2), "grad_cosine": rc / math.sqrt(r2 * c2),
                "grad_norm_ref": math.sqrt(r2), "grad_norm": math.sqrt(c2), "grad_max_abs_diff": mx.item()}

    t0 = time.time()
    loss_ref = run([padded_batch(my_samples[i:i + args.micro_batch], [1.0] * args.micro_batch, args.seq_len, pad)
                    for i in range(0, len(my_samples), args.micro_batch)])
    g_ref = local_grads()
    t1 = time.time()
    loss_pk = run([packed_batch([p], 1.0, args.pack_len, pad, isolate=True) for p in my_packs])
    res_pk = {"loss_sum": loss_pk, "loss_rel_diff": abs(loss_pk - loss_ref) / abs(loss_ref)} | compare(g_ref, local_grads())
    t2 = time.time()
    loss_ct = run([packed_batch([p], 1.0, args.pack_len, pad, isolate=False) for p in my_packs])
    res_ct = {"loss_sum": loss_ct, "loss_rel_diff": abs(loss_ct - loss_ref) / abs(loss_ref)} | compare(g_ref, local_grads())
    t3 = time.time()

    packed_ok = (res_pk["loss_rel_diff"] <= args.tol_loss_rel and res_pk["grad_rel_l2"] <= args.tol_grad_rel
                 and res_pk["grad_cosine"] >= args.min_grad_cos)
    control_ok = (res_ct["loss_rel_diff"] >= max(args.control_min_loss_rel, args.control_factor * res_pk["loss_rel_diff"])
                  and res_ct["grad_rel_l2"] >= max(args.control_min_grad_rel, args.control_factor * res_pk["grad_rel_l2"]))
    result = {
        "pass": packed_ok and control_ok, "packed_matches_per_sample": packed_ok, "control_differs": control_ok,
        "n_samples": len(samples), "n_packs": len(packs), "pack_len": args.pack_len,
        "pack_tokens": [sum(len(s.input_ids) for s in p) for p in packs],
        "pack_samples": [len(p) for p in packs],
        "n_supervised_tokens": sum(s.n_supervised for s in samples),
        "per_sample": {"loss_sum": loss_ref, "seq_len": args.seq_len}, "packed_isolated": res_pk,
        "control_not_isolated": res_ct,
        "tolerances": {k: getattr(args, k) for k in ("tol_loss_rel", "tol_grad_rel", "min_grad_cos",
                                                       "control_factor", "control_min_loss_rel",
                                                       "control_min_grad_rel")},
        "timings_s": {"setup": t0 - T_START, "per_sample": t1 - t0, "packed": t2 - t1, "control": t3 - t2},
        "world": world, "dp_shard": dp, "tp": tp, "compute_dtype": str(compute_dtype), "attn_path": args.attn_path,
        "versions": versions(),
        "args": vars(args),
    }
    if dist.get_rank() == 0:
        Path(args.output_dir).mkdir(parents=True, exist_ok=True)
        (Path(args.output_dir) / "isolation_result.json").write_text(json.dumps(result, indent=2))
    log(f"per_sample loss_sum {loss_ref:.6f} | packed {loss_pk:.6f} rel {res_pk['loss_rel_diff']:.2e} grad rel "
        f"{res_pk['grad_rel_l2']:.2e} cos {res_pk['grad_cosine']:.6f} | control {loss_ct:.6f} rel "
        f"{res_ct['loss_rel_diff']:.2e} grad rel {res_ct['grad_rel_l2']:.2e} | PASS={result['pass']}")
    dist.barrier()
    dist.destroy_process_group()
    if not result["pass"]:
        raise SystemExit(1)  # same verdict on every rank: all compared numbers are all-reduced


if __name__ == "__main__":
    main()
