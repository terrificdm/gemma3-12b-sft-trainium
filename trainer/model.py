"""Gemma 3 text model for full-parameter SFT: build, shard (TP + FSDP2), load weights, chunked loss, optimizer.

Parallel layout (mesh (dp_shard, tp), TP innermost):
  * TP: inside every decoder layer q/k/v/gate/up are column-parallel and o/down are row-parallel (DTensor
    `parallelize_module`). Everything else (embedding = tied lm_head, all RMSNorms) is replicated over TP.
  * FSDP2: every decoder layer and the root are `fully_shard`-ed over the dp_shard mesh dimension. The tied
    embedding lives in the root unit, so it is trained and sharded like every other parameter.
  * Mixed precision: master weights in `master_dtype` (fp32), compute in bf16, gradient reduction in master dtype.
  * sequence_parallel (option, off by default): the TP-replicated part of the model (embedding lookup, the four
    RMSNorms and two residual adds of every layer, final norm, chunked loss) runs on this TP rank's 1/tp of the
    micro-batch's tokens (the flattened [batch * seq] tokens split into tp contiguous parts). Attention and MLP see
    all tokens: their input is all-gathered over TP (backward: reduce-scatter), and the row-parallel o_proj /
    down_proj outputs are reduce-scattered instead of all-reduced (backward: all-gather). Attention, masks and RoPE
    are unchanged (they get the full sequence). Every TP-replicated parameter then has a partial gradient per TP rank
    (sum over TP), and the loss is a partial sum per TP rank (sum over TP).
  * vocab_parallel (option, off by default): the tied embedding = lm_head is split by vocab rows over TP (DTensor
    Shard(0) on the tp mesh, then FSDP2 over dp_shard like the column-parallel weights). The lookup is masked per
    vocab shard and summed over TP (exact); the loss is a vocab-parallel cross-entropy (each TP rank computes the
    logits of its own rows; max, sum of exponentials and target logit are combined over TP). With sequence_parallel
    too, every TP rank looks up all tokens of the micro-batch in its rows and the sum is reduce-scattered to the
    token split; each chunk of the loss all-gathers the TP ranks' hidden states of that chunk (backward: fp32
    reduce-scatter). The loss is then the full micro-batch loss on every TP rank (not a partial sum).
"""

from __future__ import annotations

import json
import math
import re
from collections import namedtuple
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F
from safetensors import safe_open
from torch.utils.checkpoint import checkpoint
from transformers import AutoConfig, Gemma3ForCausalLM

COLWISE = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "mlp.gate_proj", "mlp.up_proj")
ROWWISE = ("self_attn.o_proj", "mlp.down_proj")
# Replicated over TP but applied to the local heads only, so each TP rank holds a partial gradient (sum over TP).
TP_PARTIAL_GRAD = ("self_attn.q_norm.", "self_attn.k_norm.")
# HF Trainer (transformers 4.57.1) get_decay_parameter_names: no weight decay for these names (and nn.LayerNorm).
NO_DECAY_PATTERNS = [r"bias", r"layernorm", r"rmsnorm", r"(?:^|\.)norm(?:$|\.)", r"_norm(?:$|\.)"]
# With vocab_parallel this parameter (tied with lm_head.weight) is split by rows (vocab) over TP.
VOCAB_PARALLEL_PARAM = "model.embed_tokens.weight"
VocabParallel = namedtuple("VocabParallel", "group rank size")


def _chunk_ce(h, weight, y, w, softcap):
    logits = F.linear(h, weight)
    logits = logits.to(torch.promote_types(logits.dtype, torch.float32))
    if softcap is not None:
        logits = torch.tanh(logits / softcap) * softcap
    ce = F.cross_entropy(logits, y, ignore_index=-100, reduction="none")
    return torch.stack([(ce * w.to(ce.dtype)).sum(), ce.sum()])


class _ReduceFromTP(torch.autograd.Function):
    """Sum over the TP group in forward (in place); identity in backward: the gradient of the TP-replicated output is
    already the full gradient on every TP rank."""

    @staticmethod
    def forward(ctx, x, group):
        dist.all_reduce(x, group=group)
        ctx.mark_dirty(x)
        return x

    @staticmethod
    def backward(ctx, g):
        return g, None


class _CopyToTP(torch.autograd.Function):
    """Identity in forward; in backward the sum over the TP group of the partial gradients (each TP rank's vocab
    shard contributes its part), accumulated in at least float32 and cast back."""

    @staticmethod
    def forward(ctx, x, group):
        ctx.group = group
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        acc = g.to(torch.promote_types(g.dtype, torch.float32), copy=True)
        dist.all_reduce(acc, group=ctx.group)
        return acc.to(g.dtype), None


class _VocabParallelCE(torch.autograd.Function):
    """Per-position cross-entropy with the vocab split over the TP group.

    logits: [n, V/tp] this rank's vocab rows v0..v0+V/tp-1 (float32 or wider); target: [n] global token ids, -100 =
    ignored (CE 0, no gradient). Forward: local max, local sum of exp(logit - local max) and the target logit (0 if
    the target is in another shard) of every rank, combined after one all-gather in TP rank order, so every TP rank
    returns the same CE = log(sum_r s_r * exp(m_r - m)) + m - target logit, m = max_r m_r (as F.cross_entropy's
    log-softmax up to float rounding). Backward: d CE / d local logits = softmax over the full vocab restricted to
    the local rows, minus 1 at the target if it is local.
    """

    @staticmethod
    def forward(ctx, logits, target, v0, group, tp):
        n, vl = logits.shape
        lmax = logits.amax(dim=-1)
        ex = torch.exp(logits - lmax.unsqueeze(-1))
        t = target - v0
        local = (t >= 0) & (t < vl)
        tl = torch.where(local, t, torch.zeros_like(t))
        tgt = torch.where(local, torch.gather(logits, 1, tl.unsqueeze(-1)).squeeze(-1), torch.zeros_like(lmax))
        stats = torch.stack([lmax, ex.sum(dim=-1), tgt])
        allst = stats.new_empty(tp * 3 * n)
        dist.all_gather_single(allst, stats.reshape(-1), group=group)
        allst = allst.view(tp, 3, n)
        m = allst[:, 0].amax(dim=0)
        se = (allst[:, 1] * torch.exp(allst[:, 0] - m)).sum(dim=0)
        valid = target != -100
        zero = torch.zeros_like(m)
        ce = torch.where(valid, torch.log(se) + m - allst[:, 2].sum(dim=0), zero)
        coef = torch.where(valid, torch.exp(lmax - m) / se, zero)  # local softmax = ex * coef
        ctx.save_for_backward(ex, coef, tl, (local & valid).to(ex.dtype))
        return ce

    @staticmethod
    def backward(ctx, g):
        ex, coef, tl, hit = ctx.saved_tensors
        grad = ex * (g * coef).unsqueeze(-1)
        grad.scatter_add_(1, tl.unsqueeze(-1), (-g * hit).unsqueeze(-1))
        return grad, None, None, None, None


class _VocabParallelCEFused(torch.autograd.Function):
    """_VocabParallelCE on the lm_head output in its own dtype (the cast to at least float32 inside), with the
    element-wise chains as trainer/fused.py FusedLoss regions: the same ops and values as the eager path's cast +
    _VocabParallelCE (forward and the gradient of the uncast logits, the cast's backward included)."""

    @staticmethod
    def forward(ctx, logits, target, v0, group, tp, fused):
        n, vl = logits.shape
        lmax = fused.ce_amax(logits)
        ex = fused.ce_exp(logits, lmax)
        t = target - v0
        local = (t >= 0) & (t < vl)
        tl = torch.where(local, t, torch.zeros_like(t))
        tgt = fused.ce_tgt(logits, tl, local, lmax.dtype)
        stats = torch.stack([lmax, ex.sum(dim=-1), tgt])
        allst = stats.new_empty(tp * 3 * n)
        dist.all_gather_single(allst, stats.reshape(-1), group=group)
        allst = allst.view(tp, 3, n)
        m = allst[:, 0].amax(dim=0)
        se = (allst[:, 1] * torch.exp(allst[:, 0] - m)).sum(dim=0)
        valid = target != -100
        zero = torch.zeros_like(m)
        ce = torch.where(valid, torch.log(se) + m - allst[:, 2].sum(dim=0), zero)
        coef = torch.where(valid, torch.exp(lmax - m) / se, zero)
        ctx.save_for_backward(ex, coef, tl, (local & valid).to(ex.dtype))
        ctx.fused, ctx.dtype = fused, logits.dtype
        return ce

    @staticmethod
    def backward(ctx, g):
        ex, coef, tl, hit = ctx.saved_tensors
        gc = g * coef
        grad = ctx.fused.ce_grad(ex, gc, ctx.dtype)
        # the target column as the eager scatter_add computes it (ex * gc + (-g * hit)), then cast
        col = (torch.gather(ex, 1, tl.unsqueeze(-1)).squeeze(-1) * gc + (-g * hit)).to(ctx.dtype)
        grad.scatter_(1, tl.unsqueeze(-1), col.unsqueeze(-1))
        return grad, None, None, None, None, None


def _chunk_ce_vp(h, weight, y, w, softcap, v0, group, tp, fused=None):
    """_chunk_ce on this TP rank's vocab rows `weight` (see _VocabParallelCE); same [weighted_sum, plain_sum].
    fused (trainer.fused.FusedLoss, --compile_loss): the cast and _VocabParallelCE as _VocabParallelCEFused."""
    logits = F.linear(h, weight)
    if fused is not None:
        if softcap is not None:
            raise ValueError("compile_loss: final_logit_softcapping is not supported")
        ce = _VocabParallelCEFused.apply(logits, y, v0, group, tp, fused)
        return torch.stack([(ce * w.to(ce.dtype)).sum(), ce.sum()])
    logits = logits.to(torch.promote_types(logits.dtype, torch.float32))
    if softcap is not None:
        logits = torch.tanh(logits / softcap) * softcap
    ce = _VocabParallelCE.apply(logits, y, v0, group, tp)
    return torch.stack([(ce * w.to(ce.dtype)).sum(), ce.sum()])


class _GatherTokens(torch.autograd.Function):
    """[n, H] this TP rank's tokens -> [tp * n, H] all tokens in TP rank order (all-gather over the TP group).
    Backward: reduce-scatter (sum) of the partial gradients that every TP rank holds for all tokens."""

    @staticmethod
    def forward(ctx, x, group, tp):
        ctx.group, ctx.tp = group, tp
        out = x.new_empty((tp * x.shape[0], *x.shape[1:]))
        dist.all_gather_single(out, x.contiguous(), group=group)
        return out

    @staticmethod
    def backward(ctx, g):
        out = g.new_empty((g.shape[0] // ctx.tp, *g.shape[1:]))
        dist.reduce_scatter_single(out, g.contiguous(), group=ctx.group)
        return out, None, None


class _ScatterTokens(torch.autograd.Function):
    """[tp * n, H] partial sums over TP for all tokens -> [n, H] the sum for this TP rank's tokens (reduce-scatter).
    Backward: all-gather of the token gradients (the same full gradient on every TP rank)."""

    @staticmethod
    def forward(ctx, x, group, tp):
        ctx.group, ctx.tp = group, tp
        out = x.new_empty((x.shape[0] // tp, *x.shape[1:]))
        dist.reduce_scatter_single(out, x.contiguous(), group=group)
        return out

    @staticmethod
    def backward(ctx, g):
        out = g.new_empty((ctx.tp * g.shape[0], *g.shape[1:]))
        dist.all_gather_single(out, g.contiguous(), group=ctx.group)
        return out, None, None


class _GatherTokensFp32Grad(_GatherTokens):
    """_GatherTokens whose backward reduce-scatters in at least float32 and casts back (vocab_parallel loss: every TP
    rank's gradient of the gathered hidden states is the part from its own vocab rows, as _CopyToTP sums them)."""

    @staticmethod
    def backward(ctx, g):
        acc = g.to(torch.promote_types(g.dtype, torch.float32)).contiguous()
        out = acc.new_empty((acc.shape[0] // ctx.tp, *acc.shape[1:]))
        dist.reduce_scatter_single(out, acc, group=ctx.group)
        return out.to(g.dtype), None, None


class _PermuteRows(torch.autograd.Function):
    """x[perm] (rows) in forward; the gradient routed back with the inverse permutation (g[inv]): exact, no sums."""

    @staticmethod
    def forward(ctx, x, perm, inv):
        ctx.save_for_backward(inv)
        return x.index_select(0, perm)

    @staticmethod
    def backward(ctx, g):
        (inv,) = ctx.saved_tensors
        return g.index_select(0, inv), None, None


class _SequenceParallel:
    """State shared by the sequence-parallel hooks of all layers: the TP mesh / group / rank / size and the
    (batch, seq) shape of the micro-batch in flight (set by Gemma3ForSFT.forward; the activation-checkpoint recompute
    of a layer runs before the next micro-batch's forward and every micro-batch of a run has the same shape)."""

    def __init__(self, tp_mesh):
        self.mesh, self.group = tp_mesh, tp_mesh.get_group()
        self.rank, self.size = tp_mesh.get_local_rank(), tp_mesh.size()
        self.shape = None

    def begin(self, shape) -> slice:
        """Record the micro-batch shape; return this rank's slice of its flattened tokens."""
        n = math.prod(shape)
        if n % self.size:
            raise ValueError(f"sequence_parallel: {n} tokens per micro-batch not divisible by tp={self.size}")
        self.shape = tuple(shape)
        k = n // self.size
        return slice(self.rank * k, (self.rank + 1) * k)

    def gather(self, x):
        """Local tokens [1, n, H] -> all tokens [batch, seq, H] as a TP-replicated DTensor (input of the column-
        parallel projections). The gradients those produce are partial sums over TP and stay partial (no all-reduce):
        _GatherTokens.backward reduce-scatters them."""
        from torch.distributed.tensor import DTensor, Partial, Replicate

        full = _GatherTokens.apply(x.reshape(-1, x.shape[-1]), self.group, self.size).view(*self.shape, x.shape[-1])
        return DTensor.from_local(full, self.mesh, (Replicate(),), run_check=False, grad_placements=(Partial(),))

    def scatter(self, out):
        """Row-parallel output (DTensor, partial sums over TP) [batch, seq, H] -> this rank's tokens [1, n, H] of the
        sum. Its gradient arrives all-gathered, i.e. the same on every TP rank (replicated)."""
        from torch.distributed.tensor import Replicate

        local = out.to_local(grad_placements=(Replicate(),))
        return _ScatterTokens.apply(local.reshape(-1, local.shape[-1]), self.group, self.size).unsqueeze(0)


def _install_sequence_parallel(model, tp_mesh) -> _SequenceParallel:
    """Hooks on every layer: gather before self_attn / mlp, reduce-scatter after o_proj / down_proj (which must be
    RowwiseParallel(output_layouts=Partial(), use_local_output=False))."""
    sp = _SequenceParallel(tp_mesh)

    def attn_pre(mod, args, kwargs):
        return args, {**kwargs, "hidden_states": sp.gather(kwargs["hidden_states"])}

    def mlp_pre(mod, args):
        return (sp.gather(args[0]), *args[1:])

    def row_post(mod, args, out):
        return sp.scatter(out)

    for layer in model.model.layers:
        layer.self_attn.register_forward_pre_hook(attn_pre, with_kwargs=True)
        layer.mlp.register_forward_pre_hook(mlp_pre)
        layer.self_attn.o_proj.register_forward_hook(row_post)
        layer.mlp.down_proj.register_forward_hook(row_post)
    return sp


class Gemma3ForSFT(Gemma3ForCausalLM):
    """Gemma3ForCausalLM whose forward returns the loss only, computed as chunked lm_head + cross-entropy.

    The [tokens, 262k] logits are never materialized: each chunk of `loss_chunk` positions is recomputed in the
    backward (activation checkpoint). Returns a tensor [weighted_sum, plain_sum]:
      weighted_sum = sum_t loss_weights[t] * CE_t  (the training objective; weights carry the normalization)
      plain_sum    = sum_t CE_t over supervised positions (for metrics)
    Parameter names are the HF ones, so checkpoints load and export without renaming.
    loss_rows (trainer.data.LossRows, sequence_parallel + vocab_parallel only): every TP rank's positions are
    permuted supervised-first (exact gradient routing back) and only the first loss_rows.n_chunks chunks are run;
    the skipped positions are all unsupervised (CE 0, gradient 0), so the loss changes only in summation order.
    """

    loss_chunk = 256
    _sp = None  # _SequenceParallel when sequence parallel is on: the loss is then this TP rank's tokens' partial sum
    _vp = None  # VocabParallel(group, rank, size) of the TP mesh when the tied embedding is vocab-parallel
    _attn_recompute_cache = False  # build_model(attn_recompute_cache=True): see trainer/attention.py
    _loss_fused = None  # trainer.fused.FusedLoss with build_model(compile_loss=True) (vocab_parallel only)

    def forward(self, input_ids, attention_mask, position_ids, shift_labels, loss_weights, loss_rows=None):
        vp, sp = self._vp, self._sp
        if self._attn_recompute_cache:  # a forward without backward must not leave cached attention outputs
            from .attention import clear_recompute_cache

            clear_recompute_cache(self)
        # vocab_parallel: this TP rank's vocab rows (FSDP-unsharded, compute dtype) for the lookup and the loss
        weight = self.lm_head.weight if vp is None else self.lm_head.weight.to_local()
        if sp is None:
            if vp is None:
                emb = None
            else:
                emb = _ReduceFromTP.apply(self._vp_embed_partial(input_ids, weight), vp.group)
            hidden = self.model(
                input_ids=input_ids if emb is None else None, inputs_embeds=emb, attention_mask=attention_mask,
                position_ids=position_ids, use_cache=False
            ).last_hidden_state
            h = hidden.reshape(-1, hidden.shape[-1])
            y = shift_labels.reshape(-1)
            w = loss_weights.reshape(-1)
        else:  # embedding, layer norms, final norm and loss on this TP rank's tokens; masks and RoPE positions full
            sl = sp.begin(input_ids.shape)
            if vp is None:
                emb = self.model.embed_tokens(input_ids.reshape(1, -1)[:, sl])
            else:  # all tokens looked up in this rank's rows; the reduce-scatter sum (exact) gives this rank's tokens
                emb = _ScatterTokens.apply(self._vp_embed_partial(input_ids.reshape(-1), weight), sp.group,
                                           sp.size).unsqueeze(0)
            hidden = self.model(
                inputs_embeds=emb, attention_mask=attention_mask, position_ids=position_ids, use_cache=False
            ).last_hidden_state
            h = hidden.reshape(-1, hidden.shape[-1])
            if vp is None:
                y = shift_labels.reshape(-1)[sl]
                w = loss_weights.reshape(-1)[sl]
            else:  # [tp, n]: row r = the tokens of TP rank r, the order of the all-gathered hidden chunks
                y = shift_labels.reshape(sp.size, -1)
                w = loss_weights.reshape(sp.size, -1)
                if loss_rows is not None:  # supervised positions first on every TP rank (trainer.data.LossRows)
                    h = _PermuteRows.apply(h, loss_rows.perm[sp.rank], loss_rows.inv[sp.rank])
                    y = y.gather(1, loss_rows.perm)
                    w = w.gather(1, loss_rows.perm)
        if loss_rows is not None and (sp is None or vp is None):
            raise ValueError("loss_rows needs sequence_parallel and vocab_parallel")
        if vp is not None and sp is None:
            h = _CopyToTP.apply(h, vp.group)
        softcap = self.config.final_logit_softcapping
        total = None
        n_loss = h.shape[0] if loss_rows is None else loss_rows.n_chunks * self.loss_chunk
        for s in range(0, n_loss, self.loss_chunk):
            e = s + self.loss_chunk
            if vp is None:
                part = checkpoint(_chunk_ce, h[s:e], weight, y[s:e], w[s:e], softcap, use_reentrant=False)
            elif sp is None:
                part = checkpoint(_chunk_ce_vp, h[s:e], weight, y[s:e], w[s:e], softcap, vp.rank * weight.shape[0],
                                  vp.group, vp.size, self._loss_fused, use_reentrant=False)
            else:  # chunk s:e of every TP rank's tokens (tp x the chunk): every TP rank gets the full micro-batch loss
                hc = _GatherTokensFp32Grad.apply(h[s:e], sp.group, sp.size)
                part = checkpoint(_chunk_ce_vp, hc, weight, y[:, s:e].reshape(-1), w[:, s:e].reshape(-1), softcap,
                                  vp.rank * weight.shape[0], vp.group, vp.size, self._loss_fused, use_reentrant=False)
            total = part if total is None else total + part
        return total

    def _vp_embed_partial(self, input_ids, weight):
        """Gemma3TextScaledWordEmbedding on vocab rows: this rank looks up the ids in its shard `weight` (others give
        0, no gradient) and scales by embed_scale; the TP sum of these partials is the full embedding (exact: one
        nonzero term). The pad row keeps padding_idx semantics (no lookup gradient) on the rank that holds it."""
        emb = self.model.embed_tokens
        vl = weight.shape[0]
        t = input_ids - self._vp.rank * vl
        local = (t >= 0) & (t < vl)
        pad = None if emb.padding_idx is None else emb.padding_idx - self._vp.rank * vl
        e = F.embedding(torch.where(local, t, torch.zeros_like(t)), weight, pad if pad is not None and 0 <= pad < vl
                        else None)
        return e.masked_fill(~local.unsqueeze(-1), 0) * emb.embed_scale.to(weight.dtype)


def load_config(model_dir: str | Path, attn_implementation: str):
    config = AutoConfig.from_pretrained(model_dir)
    if getattr(config, "model_type", None) == "gemma3":  # multimodal config: take the text part
        config = config.text_config
    config.use_cache = False
    config._attn_implementation = attn_implementation
    return config


def tp_dim_of(name: str) -> int | None:
    """TP-sharded dim of a parameter's full tensor (0 column-parallel, 1 row-parallel), None if TP-replicated."""
    if any(f".{m}." in f".{name}" for m in COLWISE):
        return 0
    if any(f".{m}." in f".{name}" for m in ROWWISE):
        return 1
    return None


def decay_parameter_names(model) -> set[str]:
    pats = [re.compile(p) for p in NO_DECAY_PATTERNS]
    unique = {n for n, _ in model.named_parameters()}  # a tied weight counts once, under its first name
    names = set()
    for mod_name, mod in model.named_modules():
        if isinstance(mod, torch.nn.LayerNorm):
            continue
        for pname, _ in mod.named_parameters(recurse=False):
            full = f"{mod_name}.{pname}" if mod_name else pname
            if full in unique and not any(p.search(full.lower()) for p in pats):
                names.add(full)
    return names


def build_model(config, mesh, *, master_dtype, mixed_precision: bool, act_ckpt: bool, loss_chunk: int,
                use_fsdp: bool, device, sequence_parallel: bool = False, compile_layers: tuple = (),
                compile_backend: str = "neuron", vocab_parallel: bool = False, sdpa_qsplit: bool = False,
                layer_reshard_keep: int = 0, attn_recompute_cache: bool = False, compile_loss: bool = False,
                attn_bwd: str = "sdpa", act_ckpt_skip: int = 0):
    """Meta-device build -> TP -> FSDP2 -> empty tensors on `device`. Weights must be loaded afterwards.

    sequence_parallel: see the module docstring (needs FSDP and tp > 1).
    compile_layers: parts of every decoder layer whose element-wise ops run as compiled regions (trainer/fused.py;
    empty = all eager, the default).
    vocab_parallel: split the tied embedding / lm_head by vocab rows over TP (needs FSDP, tp > 1, vocab % tp == 0).
    sdpa_qsplit: with attention "sdpa", run it in two query halves (trainer/attention.py sdpa_qsplit; same masks).
    layer_reshard_keep: the last layer_reshard_keep decoder layers keep their gathered params after forward
    (FSDP2 reshard_after_forward=False), so backward does not all-gather them again; 0 (default): every layer
    reshards. Same values, only the collective schedule and memory change.
    attn_recompute_cache: with sdpa_qsplit and activation checkpointing, the attention outputs of the forward are kept
    for the checkpoint recompute (trainer/attention.py _CachedSDPA): same values, attention forward once per layer.
    compile_loss: with vocab_parallel, the cross-entropy's element-wise chains as compiled regions (backend
    compile_backend; trainer/fused.py FusedLoss, model._VocabParallelCEFused).
    attn_bwd: "sdpa" (default) or "varlen" (needs sdpa_qsplit and attn_recompute_cache): the same SDPA forward, the
    attention backward by the NKI varlen kernels from the cached full-row (out, lse) (trainer/varlen_attn.py; masks
    from trainer.varlen_attn.mask_pairs).
    act_ckpt_skip: with act_ckpt, the last act_ckpt_skip decoder layers are not checkpointed (they keep their
    activations for backward instead of recomputing them; same ops, so the same values); 0 (default): every layer
    checkpointed. With attn_recompute_cache their attention still runs through the cached node (same forward and
    backward), the cached pair is simply never popped."""
    from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

    if sdpa_qsplit:
        if config._attn_implementation not in ("sdpa", "sdpa_qsplit"):  # a config may be reused for a second build
            raise ValueError(f"sdpa_qsplit needs attention sdpa, got {config._attn_implementation}")
        from . import attention  # noqa: F401  (registers sdpa_qsplit with the HF AttentionInterface)

        config._attn_implementation = "sdpa_qsplit"

    with torch.device("meta"):
        model = Gemma3ForSFT._from_config(config, dtype=master_dtype)
    model.loss_chunk = loss_chunk
    if attn_recompute_cache:
        if not (sdpa_qsplit and act_ckpt):
            raise ValueError("attn_recompute_cache needs sdpa_qsplit and activation checkpointing")
        model._attn_recompute_cache = True
        for layer in model.model.layers:
            layer.self_attn.attn_recompute_cache = True
            layer.self_attn._attn_cache = []
            layer.self_attn._attn_bufs = []
    if attn_bwd not in ("sdpa", "varlen"):
        raise ValueError(f"attn_bwd {attn_bwd!r}")
    if attn_bwd == "varlen":
        if not (sdpa_qsplit and attn_recompute_cache):
            raise ValueError("attn_bwd varlen needs sdpa_qsplit and attn_recompute_cache")
        for layer in model.model.layers:
            layer.self_attn.attn_bwd = "varlen"
    if model.lm_head.weight is not model.model.embed_tokens.weight:
        raise RuntimeError("expected tied embeddings (lm_head.weight is model.embed_tokens.weight)")
    if act_ckpt:
        model.activation_checkpointing_enable(activation_checkpointing_kwargs={"use_reentrant": False})
        layers = model.model.layers
        if not 0 <= act_ckpt_skip <= len(layers):
            raise ValueError(f"act_ckpt_skip={act_ckpt_skip} not in [0, {len(layers)}]")
        for layer in layers[len(layers) - act_ckpt_skip:]:
            layer.gradient_checkpointing = False
    elif act_ckpt_skip:
        raise ValueError("act_ckpt_skip needs activation checkpointing")
    model.train()

    if sequence_parallel and (not use_fsdp or mesh["tp"].size() == 1):
        raise ValueError("sequence_parallel needs FSDP with tp > 1")
    if vocab_parallel and (not use_fsdp or mesh["tp"].size() == 1):
        raise ValueError("vocab_parallel needs FSDP with tp > 1")
    if use_fsdp:
        tp = mesh["tp"].size()
        if tp > 1:
            from torch.distributed.tensor.parallel import ColwiseParallel, RowwiseParallel, parallelize_module

            for k in ("num_attention_heads", "num_key_value_heads", "intermediate_size"):
                if getattr(config, k) % tp:
                    raise ValueError(f"{k}={getattr(config, k)} not divisible by tp={tp}")
            if sequence_parallel:  # row-parallel outputs stay partial sums; the hooks reduce-scatter them
                from torch.distributed.tensor import Partial

                row = {m: RowwiseParallel(output_layouts=Partial(), use_local_output=False) for m in ROWWISE}
            else:
                row = {m: RowwiseParallel() for m in ROWWISE}
            plan = {m: ColwiseParallel() for m in COLWISE} | row
            for layer in model.model.layers:
                parallelize_module(layer, mesh["tp"], plan)
            if sequence_parallel:
                model._sp = _install_sequence_parallel(model, mesh["tp"])
        if vocab_parallel:
            from torch.distributed.tensor import Shard, distribute_tensor

            if config.vocab_size % tp:
                raise ValueError(f"vocab_size={config.vocab_size} not divisible by tp={tp}")
            emb = model.model.embed_tokens
            emb.weight = torch.nn.Parameter(distribute_tensor(emb.weight, mesh["tp"], [Shard(0)], src_data_rank=None),
                                            requires_grad=emb.weight.requires_grad)
            model.lm_head.weight = emb.weight  # re-tie
            model._vp = VocabParallel(mesh["tp"].get_group(), mesh["tp"].get_local_rank(), tp)
        mp = MixedPrecisionPolicy(
            param_dtype=torch.bfloat16 if mixed_precision else None,
            reduce_dtype=master_dtype if mixed_precision else None,
            cast_forward_inputs=False,  # keep the fp loss weights / masks exactly as built
        )
        dp_mesh = mesh["dp_shard"]
        layers = model.model.layers
        if not 0 <= layer_reshard_keep <= len(layers):
            raise ValueError(f"layer_reshard_keep={layer_reshard_keep} not in [0, {len(layers)}]")
        for i, layer in enumerate(layers):
            fully_shard(layer, mesh=dp_mesh, mp_policy=mp,
                        reshard_after_forward=i < len(layers) - layer_reshard_keep)
        # The root keeps embedding/lm_head unsharded until backward: the chunked loss recomputes with them.
        fully_shard(model, mesh=dp_mesh, mp_policy=mp, reshard_after_forward=False)
    elif layer_reshard_keep:
        raise ValueError("layer_reshard_keep needs FSDP")
    elif mixed_precision:
        raise ValueError("mixed precision needs FSDP (use_fsdp=True); the unsharded path computes in master dtype")
    if compile_loss:
        if not vocab_parallel:
            raise ValueError("compile_loss needs vocab_parallel")
        from .fused import FusedLoss

        model._loss_fused = FusedLoss(compile_backend)
    if compile_layers:  # after TP / FSDP: instance forwards on the final module classes; their hooks stay as they are
        from . import fused

        model._fused = fused.install(model, compile_layers, compile_backend)

    model.to_empty(device=device)
    if not use_fsdp:  # Module.to_empty gives each module a new Parameter and breaks the tie; FSDP2 keeps it
        model.lm_head.weight = model.model.embed_tokens.weight
    if model.lm_head.weight is not model.model.embed_tokens.weight:
        raise RuntimeError("lm_head.weight is no longer tied to model.embed_tokens.weight")
    return model


def root_rs_input_numel(model, dp: int) -> int:
    """Elements of the root FSDP unit's reduce-scatter input: its own params (tied embedding counted once, final
    norm) with dim 0 padded to a multiple of dp, as FSDP2's foreach_reduce sizes it. A TP-sharded root param
    (vocab_parallel embedding, DTensor on the (dp_shard, tp) mesh) contributes its TP-local shape."""
    from torch.distributed.tensor import DTensor

    in_layers = {id(p) for layer in model.model.layers for p in layer.parameters()}
    seen, n = set(), 0
    for p in model.parameters():
        if id(p) in in_layers or id(p) in seen:
            continue
        seen.add(id(p))
        shape = list(p.shape)
        if isinstance(p, DTensor) and p.device_mesh.ndim == 2 and p.placements[1].is_shard():
            d = p.placements[1].dim
            shape[d] = math.ceil(shape[d] / p.device_mesh.size(1))
        n += math.ceil(shape[0] / dp) * dp * math.prod(shape[1:])
    return n


def install_root_rs_buffer(model, mode: str, dp: int, dtype, device):
    """Root reduce-scatter input allocation (the full fp32 embedding gradient, about 4 GB for 12B).

    default: FSDP2's torch.empty per backward (the caching allocator may not find a contiguous block at micro_batch 7).
    persistent: one buffer allocated now, while device memory is unfragmented, and reused every backward.
    drain: release the allocator cache right before each allocation of that buffer.
    Only where the buffer comes from changes; the reduce-scatter and its inputs are the same.
    """
    if mode == "default":
        return None
    from torch.distributed.fsdp._fully_shard._fsdp_collectives import DefaultReduceScatter

    numel = root_rs_input_numel(model, dp)

    class RootReduceScatter(DefaultReduceScatter):
        def __init__(self):
            self.buf = torch.empty(numel, dtype=dtype, device=device) if mode == "persistent" else None
            self.hits = 0

        def allocate(self, size, *, dtype, device):
            if len(size) == 1 and int(size[0]) == numel:
                self.hits += 1
                if self.buf is not None and dtype == self.buf.dtype:
                    return self.buf
                if mode == "drain":
                    torch.neuron.empty_cache()
            return super().allocate(size, dtype=dtype, device=device)

    comm = RootReduceScatter()
    model.set_custom_reduce_scatter(comm)
    return comm


class CheckpointReader:
    """Reads (slices of) tensors from a HF safetensors checkpoint without loading whole files."""

    def __init__(self, model_dir: str | Path):
        self.dir = Path(model_dir)
        index = self.dir / "model.safetensors.index.json"
        if index.exists():
            self.weight_map = json.loads(index.read_text())["weight_map"]
        else:
            single = self.dir / "model.safetensors"
            with safe_open(str(single), framework="pt") as f:
                self.weight_map = {k: single.name for k in f.keys()}
        self._files = {}

    def _slice(self, key):
        fname = self.weight_map[key]
        if fname not in self._files:
            self._files[fname] = safe_open(str(self.dir / fname), framework="pt")
        return self._files[fname].get_slice(key)

    def __contains__(self, key):
        return key in self.weight_map

    def shape(self, key):
        return tuple(self._slice(key).get_shape())

    def read(self, key, rows=None, cols=None):
        sl = self._slice(key)
        r = slice(*rows) if rows else slice(None)
        if cols is None:
            return sl[r]
        return sl[r, slice(*cols)]


def local_slice(name: str, full_shape, param, mesh, use_fsdp: bool):
    """(rows, cols) of the full tensor that this rank's local shard holds, or None for the whole tensor.

    TP splits dim 0 (column-parallel) or dim 1 (row-parallel) into tp equal parts; FSDP2 then splits dim 0 of the
    TP-local tensor like torch.chunk over dp ranks (the last ranks may hold fewer or zero rows).
    """
    if not use_fsdp:
        return None
    tp, dp = mesh["tp"].size(), mesh["dp_shard"].size()
    tp_rank, dp_rank = mesh["tp"].get_local_rank(), mesh["dp_shard"].get_local_rank()
    shape = list(full_shape)
    row0, col = 0, None
    td = tp_dim_of(name) if tp > 1 else None
    if td is None and tp > 1 and name == VOCAB_PARALLEL_PARAM and not is_tp_replicated(param):
        td = 0  # vocab_parallel: the tied embedding is split by vocab rows over TP
    if td is not None:
        if shape[td] % tp:
            raise ValueError(f"{name}: dim {td} of {full_shape} not divisible by tp={tp}")
        part = shape[td] // tp
        shape[td] = part
        if td == 0:
            row0 = tp_rank * part
        else:
            col = (tp_rank * part, (tp_rank + 1) * part)
    chunk = math.ceil(shape[0] / dp)
    start = min(dp_rank * chunk, shape[0])
    stop = min(start + chunk, shape[0])
    if len(full_shape) > 1 and col is None:
        col = (0, full_shape[1])
    return (row0 + start, row0 + stop), col


@torch.no_grad()
def load_weights(model, model_dir, mesh, use_fsdp: bool, config):
    """Each rank reads only its own shard of every parameter, then rebuilds the non-persistent buffers."""
    from torch.distributed.tensor import DTensor
    from transformers.models.gemma3.modeling_gemma3 import Gemma3RotaryEmbedding, Gemma3TextScaledWordEmbedding

    reader = CheckpointReader(model_dir)
    n = 0
    for name, param in model.named_parameters():
        key = name
        if key not in reader:
            raise KeyError(f"{key} not in checkpoint {model_dir}")
        local = param.to_local() if isinstance(param, DTensor) else param
        sl = local_slice(name, reader.shape(key), param, mesh, use_fsdp)
        src = reader.read(key) if sl is None else reader.read(key, sl[0], sl[1])
        if tuple(src.shape) != tuple(local.shape):
            raise RuntimeError(f"{name}: local shard {tuple(local.shape)} vs slice {tuple(src.shape)} {sl}")
        local.copy_(src.to(device=local.device, dtype=local.dtype))
        n += 1
    done = set()
    for mod_name, mod in model.named_modules():
        if isinstance(mod, Gemma3RotaryEmbedding):
            fresh = Gemma3RotaryEmbedding(config)  # on CPU: recomputes inv_freq for both layer types
            for bname, buf in fresh.named_buffers(recurse=False):
                getattr(mod, bname).copy_(buf)
                done.add(f"{mod_name}.{bname}" if mod_name else bname)
        elif isinstance(mod, Gemma3TextScaledWordEmbedding):
            mod.embed_scale.fill_(mod.scalar_embed_scale)
            done.add(f"{mod_name}.embed_scale")
    left = [b for b, _ in model.named_buffers() if b not in done]
    if left:
        raise RuntimeError(f"buffers not initialized: {left}")
    return n


def is_tp_replicated(param) -> bool:
    """True for parameters that every TP rank holds in full (FSDP DTensor on the dp mesh only)."""
    from torch.distributed.tensor import DTensor

    return isinstance(param, DTensor) and param.device_mesh.ndim == 1


def make_optimizer(model, lr, weight_decay, betas, eps, impl: str):
    decay = decay_parameter_names(model)
    groups = [
        {"params": [p for n, p in model.named_parameters() if n in decay], "weight_decay": weight_decay},
        {"params": [p for n, p in model.named_parameters() if n not in decay], "weight_decay": 0.0},
    ]
    kw = {"single": {"foreach": False}, "foreach": {"foreach": True}, "fused": {"fused": True}}[impl]
    return torch.optim.AdamW(groups, lr=lr, betas=betas, eps=eps, **kw), decay
