"""SDPA in two query halves for Gemma 3 on Neuron (--sdpa_qsplit 1), and the attention-output cache for the
activation-checkpoint recompute (--attn_recompute_cache 1).

  sdpa_qsplit  HF sdpa on the same dense bool masks, split by query halves: queries [0, L/2) against keys [0, L/2)
               only, queries [L/2, L) against all keys. Exact because every mask here is causal (j <= i), so the
               first half never attends keys >= L/2; skips a quarter of the score / PV work. Selected with
               build_model(sdpa_qsplit=True) (--sdpa_qsplit 1) on top of --attn sdpa.
  QSplitMask   (trainer.data.qsplit_bias_masks, --masks_on_device 1): the masks of both query halves already in the
               additive form the SDPA op receives (built once per micro-batch on the device), used as they are.
  recompute cache (module.attn_recompute_cache = True, build_model(attn_recompute_cache=True)): each SDPA call of
               sdpa_qsplit runs as _CachedSDPA, the same aten ops that F.scaled_dot_product_attention dispatches to
               (bool mask -> additive mask in the query dtype, the fused attention op, its backward op with the
               arguments of torch's derivative formula). The forward keeps (out, logsumexp); the checkpoint recompute
               of the layer takes them from a per-module FIFO instead of running attention again, and the backward
               uses them as torch's own backward would. Same values; out and logsumexp live in persistent per-layer
               buffers (about 30 MB per layer and core at the training shapes, allocated once).
Importing this module registers it with the HF AttentionInterface (trainer.model.build_model imports it).
"""

from __future__ import annotations

import torch


def _additive_mask(mask, dtype):
    """The additive form of a bool mask that F.scaled_dot_product_attention builds (0 = attend, -inf = masked)."""
    return torch.where(mask, torch.zeros((), dtype=dtype, device=mask.device),
                       torch.full((), float("-inf"), dtype=dtype, device=mask.device))


def _sdpa_fwd(q, k, v, bias, scale):
    """(out, logsumexp, aux) of the attention op F.scaled_dot_product_attention uses on this device; aux = what the
    backward op needs besides (q, k, v, bias, out, logsumexp)."""
    if q.device.type == "cpu":
        out, lse = torch.ops.aten._scaled_dot_product_flash_attention_for_cpu(q, k, v, 0.0, False, attn_mask=bias,
                                                                              scale=scale)
        return out, lse, None
    out, lse, cq, ck, mq, mk, seed, off, _ = torch.ops.aten._scaled_dot_product_fused_attention_overrideable(
        q, k, v, bias, 0.0, False, False, scale=scale)
    return out, lse, (cq, ck, mq, mk, seed, off)


def _sdpa_bwd(g, q, k, v, bias, out, lse, aux, scale):
    if q.device.type == "cpu":
        return torch.ops.aten._scaled_dot_product_flash_attention_for_cpu_backward(g, q, k, v, out, lse, 0.0, False,
                                                                                  attn_mask=bias, scale=scale)
    cq, ck, mq, mk, seed, off = aux
    dq, dk, dv, _ = torch.ops.aten._scaled_dot_product_fused_attention_overrideable_backward(
        g, q, k, v, bias, [True, True, True, False], out, lse, cq, ck, mq, mk, 0.0, False, seed, off, scale=scale)
    return dq, dk, dv


def _persist(bufs, i, *ts):
    """Copy the tensors ts into call slot i of a module's persistent buffers (allocated once with the same shapes,
    strides and dtypes, so the cache does not fragment the device allocator from step to step); returns the copies."""
    while len(bufs) <= i:
        bufs.append(None)
    cur = bufs[i]
    if cur is None or any(c.shape != t.shape or c.stride() != t.stride() or c.dtype != t.dtype or c.device != t.device
                          for c, t in zip(cur, ts)):
        cur = bufs[i] = tuple(torch.empty_strided(t.size(), t.stride(), dtype=t.dtype, device=t.device) for t in ts)
    for c, t in zip(cur, ts):
        c.copy_(t)
    return cur


class _CachedSDPA(torch.autograd.Function):
    """Attention whose output is computed once per training forward: the original forward copies (out, lse) into the
    module's persistent buffer slot of this call and pushes them onto `fifo`; the activation-checkpoint recompute
    (inside the backward graph task) pops them instead of recomputing. q, k, v and the additive mask are saved
    normally (the checkpoint recomputes them); the backward of the original node reads the slot, then drops it."""

    @staticmethod
    def forward(ctx, q, k, v, bias, scale, fifo, bufs):
        if torch._C._current_graph_task_id() != -1:  # checkpoint recompute during backward
            if not fifo:
                raise RuntimeError("attn_recompute_cache: recompute without a cached attention output")
            out, lse, aux = fifo.pop(0)
            if out.shape[:-1] != q.shape[:-1] or out.shape[-1] != v.shape[-1]:
                raise RuntimeError(f"attn_recompute_cache: cached output {tuple(out.shape)} for q {tuple(q.shape)}")
            ctx.cache = None  # the backward runs on the original forward's node, which holds the cache
        else:
            out, lse, aux = _sdpa_fwd(q, k, v, bias, scale)
            out_c, lse_c = _persist(bufs, len(fifo), out, lse)
            fifo.append((out_c, lse_c, aux))
            ctx.cache = (out_c, lse_c, aux, scale)
        ctx.save_for_backward(q, k, v, bias)
        return out.detach()  # a new alias: never the cached tensor object

    @staticmethod
    def backward(ctx, g):
        q, k, v, bias = ctx.saved_tensors
        out, lse, aux, scale = ctx.cache
        ctx.cache = None  # free the cached output now (the graph may stay referenced after backward)
        dq, dk, dv = _sdpa_bwd(g, q, k, v, bias, out, lse, aux, scale)
        return dq, dk, dv, None, None, None, None


def _cached_sdpa_attention_forward(module, query, key, value, attention_mask, scaling=None, **kwargs):
    """HF sdpa_attention_forward (explicit mask, GQA through repeat_kv, no dropout) with _CachedSDPA as the attention."""
    from transformers.integrations.sdpa_attention import repeat_kv

    if kwargs.get("dropout", 0.0) or kwargs.get("softcap") is not None:
        raise ValueError("attn_recompute_cache: dropout and softcap are not supported")
    n_rep = getattr(module, "num_key_value_groups", 1)
    if n_rep > 1:
        key, value = repeat_kv(key, n_rep), repeat_kv(value, n_rep)
    bias = attention_mask if attention_mask.dtype != torch.bool else _additive_mask(attention_mask, query.dtype)
    out = _CachedSDPA.apply(query, key, value, bias, scaling, module._attn_cache, module._attn_bufs)
    return out.transpose(1, 2).contiguous()


def clear_recompute_cache(model):
    """Drop every attention module's cached outputs (called at the start of each training forward)."""
    for layer in model.model.layers:
        if getattr(layer.self_attn, "attn_recompute_cache", False):
            layer.self_attn._attn_cache.clear()


def sdpa_qsplit_forward(module, query, key, value, attention_mask, **kwargs):
    """HF sdpa_attention_forward in two query halves (see the module docstring); needs an explicit causal mask
    [B, 1, L, L] (the trainer's attention_masks), as the is_causal path of HF sdpa would crop the keys. A module with
    attn_bwd "varlen" (build_model(attn_bwd="varlen")) runs trainer.varlen_attn.sdpa_qsplit_varlen_forward:
    the same forward, the NKI varlen backward."""
    if getattr(module, "attn_bwd", "sdpa") == "varlen":
        from .varlen_attn import sdpa_qsplit_varlen_forward

        return sdpa_qsplit_varlen_forward(module, query, key, value, attention_mask, **kwargs)
    return _sdpa_qsplit(module, query, key, value, attention_mask, **kwargs)


def _sdpa_qsplit(module, query, key, value, attention_mask, **kwargs):
    from transformers.integrations.sdpa_attention import sdpa_attention_forward

    from .data import QSplitMask

    if not isinstance(attention_mask, (torch.Tensor, QSplitMask)):
        raise TypeError("sdpa_qsplit needs the dense causal mask of trainer.data.attention_masks")
    L = query.shape[2]
    s = L // 2
    if s == 0 or key.shape[2] != L or attention_mask.shape[-2:] != (L, L):
        raise ValueError(f"sdpa_qsplit expects self-attention over one length, got q {L}, k {key.shape[2]}, "
                         f"mask {tuple(attention_mask.shape)}")
    if isinstance(attention_mask, QSplitMask):
        if attention_mask.lo.shape[-1] != s or attention_mask.lo.dtype != query.dtype:
            raise ValueError(f"QSplitMask halves {tuple(attention_mask.lo.shape)} {attention_mask.lo.dtype} for "
                             f"queries {L} {query.dtype}")
        m_lo, m_hi = attention_mask.lo, attention_mask.hi
    else:
        m_lo, m_hi = attention_mask[:, :, :s, :s], attention_mask[:, :, s:, :]
    if getattr(module, "attn_recompute_cache", False) and torch.is_grad_enabled() and query.requires_grad:
        def fwd(m, q, k, v, mask, **kw):
            return _cached_sdpa_attention_forward(m, q, k, v, mask, **kw), None
    else:
        fwd = sdpa_attention_forward
    lo, _ = fwd(module, query[:, :, :s], key[:, :, :s], value[:, :, :s], m_lo, **kwargs)
    hi, _ = fwd(module, query[:, :, s:], key, value, m_hi, **kwargs)
    return torch.cat([lo, hi], dim=1), None  # [B, L, H, d]


def register():
    from transformers import AttentionInterface

    AttentionInterface.register("sdpa_qsplit", sdpa_qsplit_forward)


register()
