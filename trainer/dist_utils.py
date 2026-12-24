"""Process group, mesh, TP gradient sync, global grad-norm clipping, device sync and memory statistics."""

from __future__ import annotations

import os
from datetime import timedelta

import torch
import torch.distributed as dist

from .model import TP_PARTIAL_GRAD, is_tp_replicated


def init_distributed(device_type: str, timeout_min: int):
    backend = "neuron" if device_type == "neuron" else "gloo"
    dist.init_process_group(backend, timeout=timedelta(minutes=timeout_min))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    if device_type == "neuron":
        torch.neuron.set_device(local_rank)
    return torch.device(device_type), local_rank


def make_mesh(device_type: str, dp: int, tp: int):
    from torch.distributed.device_mesh import init_device_mesh

    if dp * tp != dist.get_world_size():
        raise ValueError(f"dp {dp} x tp {tp} != world size {dist.get_world_size()}")
    return init_device_mesh(device_type, (dp, tp), mesh_dim_names=("dp_shard", "tp"))


def device_sync(device):
    if device.type == "neuron":
        torch.neuron.synchronize()


def _local(t):
    from torch.distributed.tensor import DTensor

    return t.to_local() if isinstance(t, DTensor) else t


@torch.no_grad()
def sync_tp_replicated_grads(model, mesh, sequence_parallel: bool = False, impl: str = "loop"):
    """TP-replicated params: q_norm/k_norm grads are partial per TP rank (sum them); all other replicated grads are
    already the full gradient on every TP rank (average them, which keeps the replicas bit-identical). With
    sequence_parallel every replicated grad is partial (each TP rank saw its own tokens only): sum them all.
    impl "loop" (default): one all-reduce per parameter; "foreach": the same sums as one all-reduce per dtype over
    the concatenated grads, copied back with one foreach copy (same elements summed, fewer collectives)."""
    tp = mesh["tp"].size()
    if tp == 1:
        return
    group = mesh["tp"].get_group()
    if impl == "foreach":
        by_dtype = {}
        for name, p in model.named_parameters():
            if p.grad is not None and is_tp_replicated(p):
                by_dtype.setdefault(_local(p.grad).dtype, []).append((name, _local(p.grad)))
        for items in by_dtype.values():
            gs = [g for _, g in items]
            flat = torch.cat([g.reshape(-1) for g in gs])
            dist.all_reduce(flat, group=group)
            torch._foreach_copy_(gs, [v.view_as(g) for v, g in zip(flat.split([g.numel() for g in gs]), gs)])
            if not sequence_parallel:
                avg = [g for name, g in items if not any(k in name for k in TP_PARTIAL_GRAD)]
                if avg:
                    torch._foreach_div_(avg, tp)
        return
    for name, p in model.named_parameters():
        if p.grad is None or not is_tp_replicated(p):
            continue
        g = _local(p.grad)
        dist.all_reduce(g, group=group)
        if not sequence_parallel and not any(k in name for k in TP_PARTIAL_GRAD):
            g.div_(tp)


@torch.no_grad()
def clip_grad_norm(model, max_norm: float, mesh, use_fsdp: bool, impl: str = "loop"):
    """Global L2 norm of all gradients, each element counted once; scales grads in place like
    torch.nn.utils.clip_grad_norm_ (coef = max_norm / (norm + 1e-6), clamped to 1). Returns (norm, coef) tensors.

    Every local shard is disjoint across ranks except TP-replicated params, which are identical on the tp ranks of
    a group: their squares get weight 1/tp before the world all-reduce.
    impl "loop" (default): per-parameter square-sum and scaling; "foreach": per-tensor norms with torch._foreach_norm
    (squared back), scaling with torch._foreach_mul_ (same formula, fewer device launches; summation order differs).
    """
    tp = mesh["tp"].size() if use_fsdp else 1
    if impl == "foreach":
        groups = {}  # (dtype, replicated) -> grads
        for _, p in model.named_parameters():
            if p.grad is not None:
                g = _local(p.grad)
                groups.setdefault((g.dtype, bool(use_fsdp and tp > 1 and is_tp_replicated(p))), []).append(g)
        sq = None
        for (dtype, replicated), gs in groups.items():
            acc_dtype = torch.promote_types(dtype, torch.float32)
            norms = torch._foreach_norm(gs, 2.0, dtype=acc_dtype)
            s = torch.stack(norms).pow(2).sum()
            if replicated:
                s = s / tp
            sq = s if sq is None else sq + s
        if use_fsdp:
            dist.all_reduce(sq)
        norm = sq.sqrt()
        coef = torch.clamp(max_norm / (norm + 1e-6), max=1.0)
        for (dtype, _), gs in groups.items():
            torch._foreach_mul_(gs, coef.to(dtype))
        return norm, coef
    grads, sq = [], None
    for _, p in model.named_parameters():
        if p.grad is None:
            continue
        g = _local(p.grad)
        grads.append(g)
        acc_dtype = torch.promote_types(g.dtype, torch.float32)
        s = g.to(acc_dtype).pow(2).sum()
        if use_fsdp and tp > 1 and is_tp_replicated(p):
            s = s / tp
        sq = s if sq is None else sq + s
    if use_fsdp:
        dist.all_reduce(sq)
    norm = sq.sqrt()
    coef = torch.clamp(max_norm / (norm + 1e-6), max=1.0)
    for g in grads:
        g.mul_(coef.to(g.dtype))
    return norm, coef


def mem_stats(device):
    """(peak allocated since last reset, currently allocated) in bytes for this process's logical core."""
    if device.type != "neuron":
        return float("nan"), float("nan")
    return float(torch.neuron.max_memory_allocated()), float(torch.neuron.memory_allocated())


ALLOC_COUNTERS = ("num_ooms", "num_alloc_retries", "num_alloc_drain_retry_ok", "num_alloc_drain_retry_fail")


def alloc_counters(device) -> list[float]:
    """This process's cumulative caching-allocator counters (ALLOC_COUNTERS: out-of-memory events and allocation
    retries after a failed device allocation) and the reserved-bytes peak since the last reset; nan off Neuron."""
    if device.type != "neuron":
        return [float("nan")] * (len(ALLOC_COUNTERS) + 1)
    from torch_neuronx.memory import memory_stats

    st = memory_stats()
    return [float(st.get(k, 0)) for k in ALLOC_COUNTERS] + [float(st.get("reserved_bytes.all.peak", 0))]


def reset_peak(device):
    if device.type == "neuron":
        torch.neuron.reset_peak_memory_stats()


def gather_floats(values: list[float], device) -> list[list[float]]:
    """All-gather a short list of floats from every rank (result[rank] = that rank's list)."""
    t = torch.tensor(values, dtype=torch.float32, device=device)
    out = torch.empty(dist.get_world_size() * len(values), dtype=torch.float32, device=device)
    dist.all_gather_into_tensor(out, t)
    return out.view(dist.get_world_size(), len(values)).cpu().tolist()
