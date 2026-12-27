"""Full-parameter SFT of Gemma 3 (text) with FSDP2 + tensor parallelism, on Trainium (TorchNeuron) or CPU (gloo).

Launch one process per logical NeuronCore (64 on trn2.48xlarge, mesh 16 dp_shard x 4 tp):
    torchrun --nproc_per_node 64 -m trainer.train --model_dir $GEMMA_ROOT/models/gemma-3-12b-text \
        --packed_data $GEMMA_ROOT/data/packed --output_dir $GEMMA_ROOT/runs/run1
(scripts/train.sh adds the Neuron environment, the device lock and the tuned options.)
CPU (tests): --device cpu, any dp x tp, e.g. torchrun --nproc_per_node 4 -m trainer.train --device cpu --tp 2 ...

Each optimizer step takes the next `global_batch` rows. A row is one sample right-padded to `seq_len` (default), or
with --pack_len one pack: the export packed in file order into pack_len-token packs with sample isolation (positions
restart at 0 per sample, block-diagonal causal masks, sliding layers also limited to the window), or with
--packed_data one pre-packed row of that directory (scripts/prepare_data.py), read in row order (no re-packing, no
shuffling). DP group d gets rows [d * per_dp, (d + 1) * per_dp) of the step, processed as micro-batches
of `micro_batch` rows. The loss weights make the step loss the mean of per-sample token means over all samples of the
step's rows (--loss_norm sample, the default; what HF Trainer computes with one sample per micro-batch) or the mean
over all supervised tokens of the step (--loss_norm token, used by scripts/train.sh), whatever the split over DP ranks
and micro-batches.

With --packed_data the last step may hold fewer than global_batch real rows. The other
positions get empty placeholder rows (all padding, no supervised token, loss weight 0), so the shape stays fixed and
no row is sampled twice; the step is normalized by its real supervised tokens only. --max_steps -1 = the full epoch.

Timing: wall_time_s of step k is the continuous wall-clock time from the end of step k-1 (for the first step: the
start of the training loop) to the end of step k. It covers everything the loop does: data fetch, batch building,
host-to-device transfer, forward/backward, gradient sync, clipping, the optimizer, the loss all-reduce, the metrics
gather and logging. Throughput over a window of steps = its tokens / (end of its last step - end of the step before
it). step_time_s (forward start to the post-optimizer sync) is also recorded.

Outputs in --output_dir: metrics.jsonl (one line per step) and summary.json (timings, throughput, memory, versions).
The rank-0 stdout has one line per optimizer step, "step k/n loss L ...": L is the training loss of step k alone (not a
mean over an interval of steps).
"""

import time

T_START = time.time()

import argparse  # noqa: E402
import gc  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import os  # noqa: E402
import random  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402

from .checkpoint import dump_full, export_hf, load_checkpoint, save_checkpoint  # noqa: E402
from .data import (ExportRows, PackedDataset, attention_masks, file_sha256, load_export,  # noqa: E402
                   loss_weights_from_counts, pack_samples, qsplit_bias_masks, rows_batch, supervised_rows)
from .dist_utils import (ALLOC_COUNTERS, alloc_counters, clip_grad_norm, device_sync, gather_floats,  # noqa: E402
                         init_distributed, make_mesh, mem_stats, reset_peak, sync_tp_replicated_grads)
from .fused import parse_parts  # noqa: E402
from .model import build_model, install_root_rs_buffer, load_config, load_weights, make_optimizer  # noqa: E402

DTYPES = {"fp32": torch.float32, "fp64": torch.float64, "bf16": torch.bfloat16}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model_dir", required=True, help="HF Gemma3ForCausalLM checkpoint (safetensors)")
    p.add_argument("--data", default=None, help="export jsonl: {idx, input_ids, labels} per line")
    p.add_argument("--packed_data", default=None,
                   help="pre-packed dataset directory (input_ids/labels/position_ids/segment_ids .npy, packs.jsonl, "
                        "meta.json, SHA256SUMS), read in row order; exclusive with --data")
    p.add_argument("--output_dir", required=True)
    p.add_argument("--device", default="neuron", choices=["neuron", "cpu"])
    p.add_argument("--tp", type=int, default=4, help="tensor-parallel size; dp_shard = world / tp")
    p.add_argument("--no_fsdp", action="store_true", help="single process, no FSDP/TP, compute in master dtype")
    p.add_argument("--global_batch", type=int, default=112,
                   help="rows (samples, or packs with --pack_len) per optimizer step")
    p.add_argument("--micro_batch", type=int, default=7, help="rows per forward/backward on each DP group")
    p.add_argument("--seq_len", type=int, default=128, help="every sample is right-padded to this length")
    p.add_argument("--pack_len", type=int, default=0,
                   help="0: one sample per row. >0: rows are isolated packs of this length (global_batch and "
                        "micro_batch then count packs; seq_len is not used)")
    p.add_argument("--max_steps", type=int, default=-1,
                   help="-1: as many full steps as the data holds; with --packed_data the full epoch including the "
                        "last, partial step (filled with empty placeholder rows)")
    p.add_argument("--steady_from", type=int, default=6,
                   help="summary.json throughput window: steps steady_from.. (the partial last step excluded)")
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--weight_decay", type=float, default=0.1)
    p.add_argument("--adam_beta1", type=float, default=0.9)
    p.add_argument("--adam_beta2", type=float, default=0.999)
    p.add_argument("--adam_eps", type=float, default=1e-8)
    p.add_argument("--adamw_impl", default="single", choices=["single", "foreach", "fused"],
                   help="single = foreach=False (default; foreach compiles one huge graph on Neuron)")
    p.add_argument("--max_grad_norm", type=float, default=1.0)
    p.add_argument("--grad_post_impl", default="loop", choices=["loop", "foreach"],
                   help="TP-replicated grad sync and grad-norm clipping: loop (default) = per parameter; foreach = one "
                        "all-reduce per dtype over the concatenated replicated grads, foreach norms and scaling")
    p.add_argument("--loss_norm", default="sample", choices=["sample", "token"],
                   help="sample (default): mean of per-sample token means over the step's samples; "
                        "token: mean over all supervised tokens of the step")
    p.add_argument("--loss_chunk", type=int, default=256, help="positions per lm_head + cross-entropy chunk")
    p.add_argument("--loss_supervised_only", type=int, default=0, choices=[0, 1],
                   help="1 (needs --sequence_parallel 1 --vocab_parallel 1): lm_head + cross-entropy only on the loss "
                        "chunks that hold supervised positions (each TP rank's positions reordered supervised-first; "
                        "chunk shapes unchanged); 0 (default): every position")
    p.add_argument("--master_dtype", default="fp32", choices=["fp32", "fp64"])
    p.add_argument("--no_mixed_precision", action="store_true", help="compute in master dtype instead of bf16")
    p.add_argument("--attn", default="sdpa", choices=["sdpa", "eager"],
                   help="sdpa (default, explicit bool masks); eager (additive masks)")
    p.add_argument("--no_act_ckpt", action="store_true", help="disable activation checkpointing")
    p.add_argument("--act_ckpt_skip", type=int, default=0,
                   help="selective activation checkpointing: the last N decoder layers keep their activations instead "
                        "of recomputing them in backward; 0 (default): every layer checkpointed")
    p.add_argument("--layer_reshard_keep", type=int, default=0,
                   help="FSDP: the last N decoder layers keep their gathered params after forward "
                        "(reshard_after_forward=False, no all-gather again in backward); 0 (default): all reshard")
    p.add_argument("--root_rs_buffer", default="default", choices=["default", "persistent", "drain"],
                   help="allocation of the root (embedding) fp32 reduce-scatter input: default (FSDP2, per backward), "
                        "persistent (allocated once after loading, reused), drain (empty the allocator cache first)")
    p.add_argument("--sequence_parallel", type=int, default=0, choices=[0, 1],
                   help="1: embedding, layer norms, residual adds, final norm and loss on 1/tp of each micro-batch's "
                        "tokens per TP rank (all-gather / reduce-scatter around attention and MLP instead of the "
                        "all-reduce; needs FSDP, tp > 1); 0 (default): replicated over TP")
    p.add_argument("--vocab_parallel", type=int, default=0, choices=[0, 1],
                   help="1: split the tied embedding / lm_head by vocab rows over TP, vocab-parallel lookup and "
                        "cross-entropy (needs FSDP, tp > 1); 0 (default): replicated over TP")
    p.add_argument("--sdpa_qsplit", type=int, default=0, choices=[0, 1],
                   help="1: with --attn sdpa, queries of the first half of each row against the first-half keys only "
                        "and the second half against all keys (exact under the causal masks; trainer/attention.py); "
                        "0 (default): one SDPA call")
    p.add_argument("--attn_recompute_cache", type=int, default=0, choices=[0, 1],
                   help="1 (needs --sdpa_qsplit 1 and activation checkpointing): keep each layer's attention output "
                        "(and logsumexp) of the forward for the checkpoint recompute instead of running attention "
                        "again (same aten ops and values; persistent buffers of about 30 MB per layer and core); "
                        "0 (default): recompute")
    p.add_argument("--masks_on_device", type=int, default=0, choices=[0, 1],
                   help="1 (needs --attn sdpa --sdpa_qsplit 1): copy the segment ids to the device and build the masks "
                        "there once per micro-batch, already in the additive form of both query halves that the SDPA "
                        "op receives (trainer.data.qsplit_bias_masks; same values); 0 (default): bool masks built "
                        "on the host, copied, and converted in every SDPA call")
    p.add_argument("--attn_bwd", default="sdpa", choices=["sdpa", "varlen"],
                   help="varlen (needs --attn sdpa --sdpa_qsplit 1 --attn_recompute_cache 1 --masks_on_device 1): the "
                        "same SDPA forward, the attention backward by the NKI varlen kernels (only the tiles inside a "
                        "packed sample, FP32-level internals; trainer/varlen_attn.py) from the cached (out, lse), "
                        "their per-sample key bounds built on the host per micro-batch (in the --prefetch_batch "
                        "thread) and uploaded once per micro-batch; sdpa (default): the SDPA backward")
    p.add_argument("--compile_layers", default="",
                   help="comma list of decoder-layer parts whose element-wise ops run as torch.compile regions "
                        "(trainer/fused.py): norm (RMSNorms + residual adds, final norm), qk (q/k norm + RoPE), "
                        "act (gelu_tanh(gate) * up), norm2 / act2 (larger regions instead of norm / act); empty "
                        "(default): all eager")
    p.add_argument("--compile_loss", type=int, default=0, choices=[0, 1],
                   help="1 (needs --vocab_parallel 1): the vocab-parallel cross-entropy's element-wise chains (cast, "
                        "row max, exp, target logit, logits gradient) as torch.compile regions (trainer/fused.py "
                        "FusedLoss, backend as --compile_backend); 0 (default): eager")
    p.add_argument("--compile_backend", default="auto", choices=["auto", "neuron", "aot_eager", "eager"],
                   help="torch.compile backend for --compile_layers: auto = neuron on the device, aot_eager on CPU; "
                        "eager = the same functions uncompiled (tests)")
    p.add_argument("--prefetch_batch", type=int, default=0, choices=[0, 1],
                   help="1: a background thread builds the next step's CPU batches and attention masks (same "
                        "functions and values) while the current step runs; host-to-device copies stay on the main "
                        "thread; 0 (default): built in the step loop")
    p.add_argument("--fb_sync", type=int, default=1, choices=[0, 1],
                   help="1 (default): wait for the device after the micro-batch loop (fwd_bwd_time_s = forward + "
                        "backward on the device); 0: no wait, the host queues the gradient sync, clipping and AdamW "
                        "while backward still runs (fwd_bwd_time_s is then the host's enqueue time; the step still "
                        "ends with the .item() sync, so wall_time_s keeps its meaning)")
    p.add_argument("--gc_mode", default="auto", choices=["auto", "step", "freeze"],
                   help="host Python garbage collector (no device arithmetic changes): auto (default): CPython's "
                        "automatic collections, whenever its allocation counters say so (a full collection scans "
                        "every tracked object of the process, on each rank at its own time); step: before the "
                        "training loop and after steps 1 and 2 (compile-time objects) gc.collect() + gc.freeze() "
                        "(those objects are never scanned again), automatic collection off, and one gc.collect() "
                        "per step after the host has queued the step, just before the step's .item() sync (while "
                        "the device runs); freeze: the same collect + freeze points (before the loop, after steps 1 "
                        "and 2), automatic collection stays on (full collections then scan only the objects created "
                        "after the last freeze)")
    p.add_argument("--gc_trace", type=int, default=0, choices=[0, 1],
                   help="1 (diagnostic): every rank writes its garbage collections (generation, start epoch, "
                        "duration, objects collected, step, forced by --gc_mode step or automatic) to "
                        "<output_dir>/gc_trace/rank<r>.jsonl at the end; 0 (default): none")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--save_steps", default="", help="comma list of steps after which to save a resume checkpoint")
    p.add_argument("--ckpt_dir", default=None, help="resume checkpoints go to <ckpt_dir>/step_<n>")
    p.add_argument("--resume_from", default=None, help="a <ckpt_dir>/step_<n> directory")
    p.add_argument("--export_hf", default=None, help="at the end, write a full HF checkpoint here")
    p.add_argument("--export_dtype", default="bf16", choices=["bf16", "fp32", "fp64"])
    p.add_argument("--dump_dir", default=None, help="tests: full params/grads per step (small models only)")
    p.add_argument("--dump_batch_steps", default="",
                   help="comma list of steps whose batches each DP group writes (tp rank 0) to --dump_batch_dir")
    p.add_argument("--dump_batch_dir", default=None,
                   help="step<k>_dp<d>.pt: rows, sample IDs and the exact input/label/position/segment/weight tensors")
    p.add_argument("--cores_per_chip", type=int, default=4, help="logical cores per Trainium2 chip (LNC=2: 4)")
    p.add_argument("--pg_timeout_min", type=int, default=120)
    return p.parse_args(argv)


def log(msg):
    if dist.get_rank() == 0:
        print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def window_stats(win, records, t_loop):
    """Throughput of the consecutive step records `win` over their continuous wall-clock window: tokens / (end of the
    window's last step - end of the step before its first step, or the loop start). None if `win` is empty."""
    if not win:
        return None
    steps = [r["step"] for r in win]
    if steps != list(range(steps[0], steps[0] + len(steps))):
        raise ValueError(f"throughput window steps are not consecutive: {steps}")
    before = [r["step_end_epoch"] for r in records if r["step"] == steps[0] - 1]
    wall = win[-1]["step_end_epoch"] - (before[0] if before else t_loop)
    walls = np.asarray([r["wall_time_s"] for r in win], dtype=float)
    out = {"first_step": steps[0], "last_step": steps[-1], "n_steps": len(win), "wall_s": wall}
    for k in ("supervised", "nonpad", "nominal"):
        n = sum(r[f"n_{k}_tokens"] for r in win)
        out[f"{k}_tokens"] = n
        out[f"{k}_tok_s"] = n / wall
    out["step_wall_s"] = {"median": float(np.median(walls)), "p95": float(np.percentile(walls, 95)),
                          "mean": float(walls.mean()), "min": float(walls.min()), "max": float(walls.max())}
    return out


def dynamo_counters():
    """torch._dynamo counters of this process (captured frames and graphs, recompiles, graph breaks)."""
    from torch._dynamo.utils import counters

    return {k: dict(v) for k, v in counters.items() if v}


def versions():
    import transformers

    v = {"torch": torch.__version__, "transformers": transformers.__version__}
    try:
        import torch_neuronx

        v["torch_neuronx"] = torch_neuronx.__version__
    except Exception:
        pass
    return v


def main(argv=None):
    args = parse_args(argv)
    device, local_rank = init_distributed(args.device, args.pg_timeout_min)
    rank, world = dist.get_rank(), dist.get_world_size()
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    use_fsdp = not args.no_fsdp
    if not use_fsdp and world != 1:
        raise ValueError("--no_fsdp is the single-process reference; launch 1 process")
    tp = args.tp if use_fsdp else 1
    if world % tp:
        raise ValueError(f"world {world} not divisible by tp {tp}")
    dp = world // tp
    mesh = make_mesh(device.type, dp, tp)
    dp_rank = mesh["dp_shard"].get_local_rank()
    # First device collective: brings up the runtime and the communicator (part of environment init).
    warm = torch.ones(1, device=device)
    dist.all_reduce(warm)
    device_sync(device)
    t_env = time.time()
    log(f"env ready in {t_env - T_START:.1f}s: world {world} = dp_shard {dp} x tp {tp}, device {device.type}")

    master_dtype = DTYPES[args.master_dtype]
    mixed = use_fsdp and not args.no_mixed_precision
    compute_dtype = torch.bfloat16 if mixed else master_dtype
    acc_dtype = torch.float32 if device.type == "neuron" else master_dtype
    config = load_config(args.model_dir, args.attn)
    compile_parts = parse_parts(args.compile_layers)
    compile_backend = args.compile_backend if args.compile_backend != "auto" else (
        "neuron" if device.type == "neuron" else "aot_eager")
    model = build_model(config, mesh, master_dtype=master_dtype, mixed_precision=mixed, act_ckpt=not args.no_act_ckpt,
                        loss_chunk=args.loss_chunk, use_fsdp=use_fsdp, device=device,
                        sequence_parallel=bool(args.sequence_parallel), compile_layers=compile_parts,
                        compile_backend=compile_backend, vocab_parallel=bool(args.vocab_parallel),
                        sdpa_qsplit=bool(args.sdpa_qsplit), layer_reshard_keep=args.layer_reshard_keep,
                        attn_recompute_cache=bool(args.attn_recompute_cache), compile_loss=bool(args.compile_loss),
                        attn_bwd=args.attn_bwd, act_ckpt_skip=args.act_ckpt_skip)
    if args.act_ckpt_skip:
        log(f"activation checkpointing: {sum(bool(m.gradient_checkpointing) for m in model.model.layers)} of "
            f"{len(model.model.layers)} decoder layers")
    t_built = time.time()
    n_loaded = load_weights(model, args.model_dir, mesh, use_fsdp, config)
    root_rs = None
    if use_fsdp and mixed:
        root_rs = install_root_rs_buffer(model, args.root_rs_buffer, dp, master_dtype, device)
    elif args.root_rs_buffer != "default":
        raise ValueError("--root_rs_buffer needs FSDP with mixed precision")
    device_sync(device)
    dist.barrier()
    t_model = time.time()
    mem_load = gather_floats(list(mem_stats(device)), device)  # [rank] -> [peak, allocated] bytes after load
    n_params = sum(p.numel() for p in model.parameters())
    log(f"model ready in {t_model - t_env:.1f}s (build+shard {t_built - t_env:.1f}s, load {t_model - t_built:.1f}s): "
        f"{n_loaded} tensors, {n_params / 1e9:.3f}B params, master {args.master_dtype}, compute {compute_dtype}")
    if args.sequence_parallel:
        log(f"sequence_parallel: embedding, layer norms, final norm and loss on 1/{tp} of each micro-batch's tokens per "
            f"TP rank; all-gather / reduce-scatter around attention and MLP")
    if args.vocab_parallel:
        log(f"vocab_parallel: tied embedding / lm_head split over tp {tp}: {config.vocab_size // tp} vocab rows per TP "
            f"rank, vocab-parallel lookup and cross-entropy")
    if args.loss_supervised_only and not (args.sequence_parallel and args.vocab_parallel):
        raise ValueError("--loss_supervised_only 1 needs --sequence_parallel 1 --vocab_parallel 1")
    if args.loss_supervised_only:
        log(f"loss_supervised_only: lm_head + cross-entropy only on the {args.loss_chunk}-position chunks that hold "
            f"supervised positions (positions reordered supervised-first per TP rank)")
    if args.sdpa_qsplit:
        log("sdpa_qsplit: SDPA in two query halves per row (first half against the first-half keys only)")
    if args.attn_recompute_cache:
        log("attn_recompute_cache: attention outputs of the forward kept for the checkpoint recompute")
    if args.masks_on_device and not (args.attn == "sdpa" and args.sdpa_qsplit):
        raise ValueError("--masks_on_device 1 needs --attn sdpa --sdpa_qsplit 1")
    if args.masks_on_device:
        log(f"masks_on_device: masks built on the device per micro-batch in the additive {compute_dtype} form of "
            f"both query halves")
    if args.attn_bwd == "varlen":
        if not (args.attn == "sdpa" and args.sdpa_qsplit and args.attn_recompute_cache and args.masks_on_device):
            raise ValueError("--attn_bwd varlen needs --attn sdpa --sdpa_qsplit 1 --attn_recompute_cache 1 "
                             "--masks_on_device 1")
        from .varlen_attn import build_bounds, mask_pairs
        log(f"attn_bwd varlen: attention backward by the NKI varlen kernels from the cached (out, lse); key bounds "
            f"built on the host per micro-batch ({compute_dtype} kernels), uploaded once per micro-batch")
    if args.compile_loss:
        log(f"compile_loss: vocab-parallel cross-entropy element-wise regions compiled (backend {compile_backend})")
    if compile_parts:
        log(f"compile_layers: {','.join(compile_parts)} of every decoder layer as torch.compile regions "
            f"(backend {compile_backend}, fullgraph, static shapes)")

    optim, decay = make_optimizer(model, args.lr, args.weight_decay, (args.adam_beta1, args.adam_beta2),
                                  args.adam_eps, args.adamw_impl)
    log(f"AdamW({args.adamw_impl}): weight decay {args.weight_decay} on {len(decay)} tensors, 0 on "
        f"{sum(1 for _ in model.parameters()) - len(decay)}")

    if (args.data is None) == (args.packed_data is None):
        raise ValueError("give exactly one of --data (export jsonl) and --packed_data (pre-packed directory)")
    G = args.global_batch
    if args.packed_data:
        # Pre-packed rows in their stored order; a partial last step is filled with empty placeholder rows.
        rows = PackedDataset(args.packed_data)
        if args.pack_len not in (0, rows.pack_len):
            raise ValueError(f"--pack_len {args.pack_len} vs pack length {rows.pack_len} of {args.packed_data}")
        if rows.pad_id != config.pad_token_id:
            raise ValueError(f"pad_id {rows.pad_id} of {args.packed_data} vs model pad_token_id {config.pad_token_id}")
        pack_len = row_len = rows.pack_len
        data_sha, data_src = rows.sha256, args.packed_data
        n_samples_in_data = sum(len(p["ids"]) for p in rows.packs)
        epoch_steps = math.ceil(len(rows) / G)
    else:
        samples = load_export(args.data)
        data_sha, data_src = file_sha256(args.data), args.data
        n_samples_in_data = len(samples)
        # A unit is one batch row: a single sample (right-padded to seq_len) or a pack of samples (--pack_len).
        rows = ExportRows(pack_samples(samples, args.pack_len) if args.pack_len > 0 else [[s] for s in samples])
        pack_len = args.pack_len
        row_len = args.pack_len if args.pack_len > 0 else args.seq_len
        epoch_steps = len(rows) // G
    if G % dp or (G // dp) % args.micro_batch:
        raise ValueError(f"global_batch {G} must split into dp {dp} x k x micro_batch {args.micro_batch}")
    per_dp = G // dp
    if args.sequence_parallel and (args.micro_batch * row_len) % tp:
        raise ValueError(f"sequence_parallel: micro_batch {args.micro_batch} x row length {row_len} tokens not "
                         f"divisible by tp {tp}")
    max_steps = args.max_steps if args.max_steps > 0 else epoch_steps
    if max_steps > epoch_steps:
        raise ValueError(f"{max_steps} steps x {G} rows > {len(rows)} rows in {data_src} (pack_len {pack_len})")
    mask_dtype = torch.bool if args.attn == "sdpa" else compute_dtype
    save_steps = {int(s) for s in args.save_steps.split(",") if s.strip()}

    step0, cursor = 0, 0
    if args.resume_from:
        st = load_checkpoint(args.resume_from, model, optim, device, use_fsdp)
        for k, v in (("data_sha256", data_sha), ("global_batch", G), ("dp", dp), ("tp", tp)):
            if st[k] != v:
                raise ValueError(f"resume: {k} {st[k]} in checkpoint vs {v} now")
        if st.get("pack_len", 0) != pack_len:  # the data cursor counts rows (samples or packs)
            raise ValueError(f"resume: pack_len {st.get('pack_len', 0)} in checkpoint vs {pack_len} now")
        step0, cursor = st["step"], st["cursor"]
        log(f"resumed from {args.resume_from}: step {step0}, data cursor {cursor}")
    t_ready = time.time()

    out_dir = Path(args.output_dir)
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)
    metrics_f = open(out_dir / "metrics.jsonl", "a") if rank == 0 else None
    dp_group = mesh["dp_shard"].get_group()
    dump_batch_steps = {int(s) for s in args.dump_batch_steps.split(",") if s.strip()}
    if dump_batch_steps and not args.dump_batch_dir:
        raise ValueError("--dump_batch_steps needs --dump_batch_dir")
    tp_rank = mesh["tp"].get_local_rank()
    records, nonfinite, mem = [], 0, []
    unit = "packs" if pack_len > 0 else "samples"
    log(f"training steps {step0 + 1}..{max_steps} of {epoch_steps}: {G} {unit}/step = {dp} DP x "
        f"{per_dp // args.micro_batch} micro-batches x {args.micro_batch}, row length {row_len}, "
        f"loss_norm {args.loss_norm}, seed {args.seed}, data {data_src} ({len(rows)} rows, in stored order)")
    norm_desc = {"token": "mean over all supervised tokens of the step's rows",
                 "sample": "mean of per-sample token means over the step's samples"}[args.loss_norm]
    log(f"log format: one line per optimizer step, 'step k/n loss L': L is the training loss of step k alone "
        f"({norm_desc}), not a mean over an interval of steps; wall = continuous wall-clock time since the end of the "
        f"previous step")

    mine = range(dp_rank * per_dp, (dp_rank + 1) * per_dp)
    micro_starts = range(mine.start, mine.stop, args.micro_batch)

    def step_rows(row0):
        """The step's real rows (positions n_real.. are placeholders), supervised counts and loss weights."""
        real = range(row0, min(row0 + G, len(rows)))
        counts = rows.supervised_counts(real)
        flat_w = iter(loss_weights_from_counts([c for cs in counts for c in cs], args.loss_norm))
        return real, counts, [[next(flat_w) for _ in cs] for cs in counts]

    def micro_rows(row0, n_real, weights, m0):
        idx = range(m0, m0 + args.micro_batch)
        mb_rows = [list(zip(rows.samples(row0 + i), weights[i])) if i < n_real else [] for i in idx]
        return idx, mb_rows, rows_batch(mb_rows, row_len, config.pad_token_id)

    def host_masks(b):
        if args.attn_bwd == "varlen":  # the backward's key bounds and their tables, on the CPU
            return build_bounds(b.segment_ids, config.sliding_window, compute_dtype)
        return None if args.masks_on_device else attention_masks(b.segment_ids, config.sliding_window, mask_dtype)

    def device_masks(b, masks):
        if args.masks_on_device:
            qsplit = qsplit_bias_masks(b.segment_ids.to(device), config.sliding_window, compute_dtype)
            if args.attn_bwd == "varlen":  # {layer type: MaskPair}; uploads the bounds tables
                return mask_pairs(qsplit, masks, b.segment_ids)
            return qsplit
        return {k: v.to(device) for k, v in masks.items()}

    def loss_rows_of(b):
        return supervised_rows(b.shift_labels, tp, args.loss_chunk) if args.loss_supervised_only else None

    def host_step(row0):
        """--prefetch_batch: everything step_rows / micro_rows / attention_masks build for one step, on the CPU."""
        real, counts, weights = step_rows(row0)
        mbs = []
        for m0 in micro_starts:
            idx, mb_rows, b = micro_rows(row0, len(real), weights, m0)
            mbs.append((idx, mb_rows, b, host_masks(b), loss_rows_of(b)))
        return row0, real, counts, weights, mbs

    prefetch = None
    if args.prefetch_batch:
        from concurrent.futures import ThreadPoolExecutor

        prefetch = ThreadPoolExecutor(max_workers=1, thread_name_prefix="prefetch_batch")
    pending = None

    gc_events, gc_state = [], {"step": 0, "forced": False, "t0": 0.0}
    if args.gc_trace:
        def gc_cb(phase, info):
            if phase == "start":
                gc_state["t0"] = time.time()
            else:
                gc_events.append({"step": gc_state["step"], "gen": info["generation"], "start_epoch": gc_state["t0"],
                                  "dur_s": time.time() - gc_state["t0"], "collected": info["collected"],
                                  "forced": gc_state["forced"]})
        gc.callbacks.append(gc_cb)

    def gc_step(freeze):
        """--gc_mode step / freeze: one full collection (and optionally freezing the survivors) at a fixed point."""
        gc_state["forced"] = True
        gc.collect()
        gc_state["forced"] = False
        if freeze:
            gc.freeze()

    if args.gc_mode == "step":
        gc_step(freeze=True)
        gc.disable()
        log(f"gc_mode step: automatic collection off, {gc.get_freeze_count()} setup objects frozen; one collection "
            f"per step before the .item() sync, survivors frozen after steps 1 and 2")
    elif args.gc_mode == "freeze":
        gc_step(freeze=True)
        log(f"gc_mode freeze: {gc.get_freeze_count()} setup objects frozen; automatic collection on; collect + "
            f"freeze again after steps 1 and 2")

    t_loop = t_prev = time.time()  # continuous timing: step k's wall window is (end of step k-1, end of step k]
    for step in range(step0, max_steps):
        row0 = cursor
        if prefetch is not None:  # the first step builds its batches inside its own window
            got_row0, real, counts, weights, mbs = (pending or prefetch.submit(host_step, row0)).result()
            if got_row0 != row0:
                raise RuntimeError(f"prefetched rows from {got_row0}, data cursor at {row0}")
            pending = prefetch.submit(host_step, row0 + len(real)) if step + 1 < max_steps else None
        else:
            real, counts, weights = step_rows(row0)
        n_real = len(real)
        gc_state["step"] = step + 1
        dump_b = [] if step + 1 in dump_batch_steps and tp_rank == 0 else None
        reset_peak(device)
        t0 = time.time()
        acc = torch.zeros(2, dtype=acc_dtype, device=device)
        for j, m0 in enumerate(micro_starts):
            if prefetch is not None:
                idx, mb_rows, b, masks, lrows = mbs[j]
            else:
                idx, mb_rows, b = micro_rows(row0, n_real, weights, m0)
            if dump_b is not None:
                dump_b.append({"rows": [row0 + i if i < n_real else None for i in idx],
                               "sample_ids": [[s.sid for s, _ in r] for r in mb_rows],
                               "sample_idx": [[s.idx for s, _ in r] for r in mb_rows], "batch": vars(b)})
            if prefetch is None:
                masks = host_masks(b)
                lrows = loss_rows_of(b)
            out = model(
                input_ids=b.input_ids.to(device),
                attention_mask=device_masks(b, masks),
                position_ids=b.position_ids.to(device),
                shift_labels=b.shift_labels.to(device),
                loss_weights=b.loss_weights.to(device=device, dtype=acc_dtype),
                **({} if lrows is None else {"loss_rows": lrows.to(device)}),
            )
            # FSDP averages gradients over dp ranks; the loss weights already normalize over the whole step.
            # (sequence_parallel: each TP rank backpropagates the partial loss of its tokens; the TP collectives in
            # the layers combine the gradients. With vocab_parallel too, every TP rank holds the full micro-batch loss.)
            (out[0] * dp).backward()
            acc += out.detach().to(acc_dtype)
        if args.fb_sync:
            device_sync(device)
        t_fb = time.time()
        if use_fsdp:
            sync_tp_replicated_grads(model, mesh, bool(args.sequence_parallel), args.grad_post_impl)
        if args.dump_dir:
            dump_full(model, Path(args.dump_dir) / f"grads_step{step + 1}.pt", grads=True)
        norm, coef = clip_grad_norm(model, args.max_grad_norm, mesh, use_fsdp, args.grad_post_impl)
        optim.step()
        optim.zero_grad(set_to_none=True)
        if use_fsdp:  # sum over DP groups (TP replicas once); sequence_parallel: also over the TP partial sums
            # (sequence_parallel with vocab_parallel: the loss is replicated over TP again, DP groups only)
            sp_partial = args.sequence_parallel and not args.vocab_parallel
            dist.all_reduce(acc, group=None if sp_partial else dp_group)
        if args.gc_mode == "step" or (args.gc_mode == "freeze" and step - step0 < 2):
            gc_step(freeze=step - step0 < 2)
        loss, loss_sum, gn, cf = acc[0].item(), acc[1].item(), norm.item(), coef.item()  # .item() syncs the device
        t1 = time.time()
        cursor += n_real

        peak, alloc = mem_stats(device)
        mem = gather_floats([peak, alloc, *alloc_counters(device)], device)  # [rank] -> peak, alloc, counters
        t_end = time.time()
        n_sup = sum(sum(cs) for cs in counts)
        first_idx, first_sid = rows.first(row0)
        rec = {
            "step": step + 1, "loss": loss, "token_mean_loss": loss_sum / n_sup, "loss_sum": loss_sum,
            "n_supervised_tokens": n_sup, "n_samples": sum(len(cs) for cs in counts), "n_rows": G,
            "n_real_rows": n_real, "n_placeholder_rows": G - n_real, "partial_step": n_real < G,
            "row_len": row_len, "n_nominal_tokens": n_real * row_len,
            "n_nonpad_tokens": sum(sum(rows.lengths(r)) for r in real), "grad_norm": gn, "clip_coef": cf,
            "lr": optim.param_groups[0]["lr"], "step_time_s": t1 - t0, "fwd_bwd_time_s": t_fb - t0,
            "optim_time_s": t1 - t_fb, "wall_time_s": t_end - t_prev, "step_end_epoch": t_end,
            "finite": math.isfinite(loss) and math.isfinite(gn),
            "first_sample_idx": first_idx, "first_sample_id": first_sid, "first_row": row0, "data_cursor": cursor,
        }
        t_prev = t_end
        if device.type == "neuron":
            peaks = [r[0] for r in mem]
            chips = [sum(peaks[c:c + args.cores_per_chip]) for c in range(0, world, args.cores_per_chip)]
            rec |= {"peak_mem_core_gib_max": max(peaks) / 2**30, "peak_mem_core_gib_min": min(peaks) / 2**30,
                    "peak_mem_chip_gib_max": max(chips) / 2**30,
                    "alloc_mem_core_gib_max": max(r[1] for r in mem) / 2**30,
                    "reserved_peak_core_gib_max": max(r[2 + len(ALLOC_COUNTERS)] for r in mem) / 2**30}
            # cumulative since process start, summed over ranks: allocator OOM events and retries
            rec |= {f"alloc_{k}_total": sum(r[2 + i] for r in mem) for i, k in enumerate(ALLOC_COUNTERS)}
        nonfinite += 0 if rec["finite"] else 1
        records.append(rec)
        if rank == 0:
            metrics_f.write(json.dumps(rec) + "\n")
            metrics_f.flush()
        log(f"step {step + 1}/{max_steps} loss {loss:.6f} (token mean {rec['token_mean_loss']:.6f}) grad_norm "
            f"{gn:.6f} clip {cf:.4f} {rec['step_time_s']:.1f}s wall {rec['wall_time_s']:.2f}s"
            + (f" peak/core {rec['peak_mem_core_gib_max']:.2f} GiB" if "peak_mem_core_gib_max" in rec else "")
            + (f" [partial step: {n_real} real rows + {G - n_real} empty placeholders]" if n_real < G else ""))
        if dump_b is not None:
            Path(args.dump_batch_dir).mkdir(parents=True, exist_ok=True)
            torch.save(dump_b, Path(args.dump_batch_dir) / f"step{step + 1}_dp{dp_rank}.pt")
        if args.dump_dir:
            dump_full(model, Path(args.dump_dir) / f"params_step{step + 1}.pt")
        if step + 1 in save_steps:
            if not args.ckpt_dir:
                raise ValueError("--save_steps needs --ckpt_dir")
            ts = time.time()
            save_checkpoint(Path(args.ckpt_dir) / f"step_{step + 1}", model, optim,
                            {"step": step + 1, "cursor": cursor, "data_sha256": data_sha, "global_batch": G,
                             "dp": dp, "tp": tp, "seed": args.seed, "pack_len": pack_len}, device, use_fsdp)
            log(f"saved resume checkpoint step_{step + 1} in {time.time() - ts:.1f}s")
    if prefetch is not None:
        prefetch.shutdown()
    if args.gc_trace:
        gc.callbacks.remove(gc_cb)
        (out_dir / "gc_trace").mkdir(parents=True, exist_ok=True)
        with open(out_dir / "gc_trace" / f"rank{rank}.jsonl", "w") as f:
            for e in gc_events:
                f.write(json.dumps(e) + "\n")

    t_export = None
    if args.export_hf:
        ts = time.time()
        export_hf(model, config, args.export_hf, args.model_dir, DTYPES[args.export_dtype])
        t_export = time.time() - ts
        log(f"exported HF checkpoint to {args.export_hf} in {t_export:.1f}s")

    fallback = None
    if device.type == "neuron":
        try:
            import torch_neuronx

            fallback = [str(o) for o in torch_neuronx.get_fallback_ops()]
        except Exception as e:  # report, do not fail the run
            fallback = f"unavailable: {e}"
    if rank == 0:
        metrics_f.close()
        summary = {
            "args": vars(args), "versions": versions(), "world": world, "dp_shard": dp, "tp": tp,
            "n_params": n_params, "data_sha256": data_sha, "n_samples_in_data": n_samples_in_data,
            "n_rows_in_data": len(rows), "epoch_steps": epoch_steps,
            "timings_s": {
                "process_start_epoch": T_START, "env_init": t_env - T_START, "model_build_shard": t_built - t_env, "weight_load": t_model - t_built,
                "model_load": t_model - t_env, "resume_load": t_ready - t_model, "export_hf": t_export,
                "steps": [r["step_time_s"] for r in records], "step_walls": [r["wall_time_s"] for r in records],
                "loop_start_epoch": t_loop, "total": time.time() - T_START,
            },
            "throughput": {"steady_window": window_stats(
                [r for r in records if r["step"] >= args.steady_from and not r["partial_step"]], records, t_loop),
                           "all_steps": window_stats(records, records, t_loop)},
            "mem_after_load_gib": None if device.type != "neuron" else {
                "peak_core_max": max(r[0] for r in mem_load) / 2**30,
                "alloc_core_max": max(r[1] for r in mem_load) / 2**30},
            "peak_mem_per_rank_gib_last_step": None if device.type != "neuron" else [r[0] / 2**30 for r in mem],
            "nonfinite_steps": nonfinite, "skipped_steps": 0, "cpu_fallback_ops_rank0": fallback,
            "root_rs_buffer": {"mode": args.root_rs_buffer, "hits_rank0": root_rs.hits if root_rs else None},
            "compile_layers": {"parts": list(compile_parts), "backend": compile_backend if compile_parts else None,
                               "dynamo_counters_rank0": dynamo_counters() if compile_parts else None},
            "steps": records,
        }
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    log(f"done: {len(records)} steps, non-finite {nonfinite}")
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
