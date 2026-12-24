"""Sharded resume checkpoints (torch.distributed.checkpoint), full HF export and full-tensor dumps for tests."""

from __future__ import annotations

import copy
import json
import random
import shutil
from pathlib import Path

import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp

_GLOO = None


def _gloo_group():
    """DCP coordinates with object collectives; run them on a CPU (gloo) group whatever the device backend."""
    global _GLOO
    if _GLOO is None:
        _GLOO = dist.new_group(backend="gloo")
    return _GLOO


def _rng_state(device):
    state = {"torch": torch.get_rng_state(), "python": random.getstate()}
    if device.type == "neuron":
        state["neuron"] = torch.neuron.get_rng_state()
    return state


def _set_rng_state(state, device):
    torch.set_rng_state(state["torch"])
    random.setstate(state["python"])
    if device.type == "neuron" and "neuron" in state:
        torch.neuron.set_rng_state(state["neuron"])


def _state_dicts(model, optim, use_fsdp):
    from torch.distributed.checkpoint.state_dict import get_state_dict

    if use_fsdp:
        return get_state_dict(model, optim)
    return model.state_dict(), optim.state_dict()


def save_checkpoint(path, model, optim, trainer_state: dict, device, use_fsdp: bool):
    """<path>/dcp: model + optimizer shards; <path>/rng/rank<r>.pt; <path>/trainer_state.json (step, data cursor)."""
    path = Path(path)
    rank = dist.get_rank()
    msd, osd = _state_dicts(model, optim, use_fsdp)
    dcp.save({"model": msd, "optim": osd}, checkpoint_id=str(path / "dcp"), process_group=_gloo_group())
    (path / "rng").mkdir(parents=True, exist_ok=True)
    torch.save(_rng_state(device), path / "rng" / f"rank{rank}.pt")
    dist.barrier(group=_gloo_group())
    if rank == 0:
        (path / "trainer_state.json").write_text(json.dumps(trainer_state, indent=2))
    dist.barrier(group=_gloo_group())


def load_checkpoint(path, model, optim, device, use_fsdp: bool) -> dict:
    from torch.distributed.checkpoint.state_dict import set_state_dict

    path = Path(path)
    msd, osd = _state_dicts(model, optim, use_fsdp)  # initializes the optimizer state so DCP has targets
    state = {"model": msd, "optim": osd}
    dcp.load(state, checkpoint_id=str(path / "dcp"), process_group=_gloo_group())
    if use_fsdp:
        set_state_dict(model, optim, model_state_dict=state["model"], optim_state_dict=state["optim"])
    else:
        model.load_state_dict(state["model"])
        optim.load_state_dict(state["optim"])
    rng_file = path / "rng" / f"rank{dist.get_rank()}.pt"
    _set_rng_state(torch.load(rng_file, weights_only=False), device)
    return json.loads((path / "trainer_state.json").read_text())


def _full(t, dtype=None):
    from torch.distributed.tensor import DTensor

    t = t.detach()
    if dtype is not None:
        t = t.to(dtype)
    return t.full_tensor() if isinstance(t, DTensor) else t


@torch.no_grad()
def export_hf(model, config, out_dir, src_model_dir, dtype=torch.bfloat16, shard_bytes=5 * 1024**3):
    """Gather every parameter (collective) and let rank 0 write a standard HF Gemma3ForCausalLM checkpoint:
    safetensors shards + index, config.json, and the tokenizer / generation files copied from the source dir."""
    from safetensors.torch import save_file

    out_dir = Path(out_dir)
    rank = dist.get_rank()
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)
    shards, cur, cur_bytes, total = [], {}, 0, 0
    for name, p in model.named_parameters():  # tied lm_head appears once, as model.embed_tokens.weight
        full = _full(p, dtype)
        if rank == 0:
            t = full.cpu().contiguous()
            if cur and cur_bytes + t.numel() * t.element_size() > shard_bytes:
                shards.append(cur)
                cur, cur_bytes = {}, 0
            cur[name] = t
            cur_bytes += t.numel() * t.element_size()
            total += t.numel() * t.element_size()
        del full
    if rank == 0:
        shards.append(cur)
        weight_map = {}
        n = len(shards)
        for i, sd in enumerate(shards):
            fname = f"model-{i + 1:05d}-of-{n:05d}.safetensors"
            save_file(sd, str(out_dir / fname), metadata={"format": "pt"})
            weight_map.update({k: fname for k in sd})
        (out_dir / "model.safetensors.index.json").write_text(
            json.dumps({"metadata": {"total_size": total}, "weight_map": weight_map}, indent=2))
        cfg = copy.deepcopy(config)
        cfg.architectures = ["Gemma3ForCausalLM"]
        cfg.dtype = dtype
        cfg.use_cache = True
        cfg.save_pretrained(out_dir)
        for f in Path(src_model_dir).iterdir():
            if f.name.startswith("tokenizer") or f.name in (
                    "special_tokens_map.json", "added_tokens.json", "generation_config.json"):
                shutil.copy2(f, out_dir / f.name)
    dist.barrier()


@torch.no_grad()
def dump_full(model, path, grads: bool = False):
    """Rank 0 saves {name: full tensor} of params (or their grads) to `path`. Collective; small models only."""
    out = {}
    for name, p in model.named_parameters():
        t = p.grad if grads else p
        if t is None:
            continue
        full = _full(t)
        if dist.get_rank() == 0:
            out[name] = full.cpu().clone()
    if dist.get_rank() == 0:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(out, path)
    dist.barrier()
