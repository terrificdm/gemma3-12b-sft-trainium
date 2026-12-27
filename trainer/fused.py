"""Compiled element-wise regions of the Gemma 3 decoder layer (--compile_layers; off by default).

In eager mode every element-wise op of a layer (the RMSNorm's cast / pow / mean / rsqrt / mul, the q/k norms, RoPE,
the GELU-tanh * up product, and their backward ops) is one device execution that reads and writes HBM. Here those ops
are grouped into a few pure functions of plain tensors, each compiled with torch.compile (one forward and one backward
graph per function and shape). Matmuls, attention, the residual adds, the TP / sequence-parallel collectives, the FSDP
hooks and activation checkpointing stay eager and unchanged; the compiled functions only see local tensors.

The functions compute exactly what the HF modules compute (transformers 5.27.1 Gemma3RMSNorm, Gemma3Attention q/k norm
+ apply_rotary_pos_emb, Gemma3MLP with gelu_pytorch_tanh), op for op and in the same dtypes. Eager (backend "eager")
they give the same numbers as the HF modules; compiled, the compiler may fuse and reorder the fp32 arithmetic inside a
region (BF16-level differences; check them with a short parity run against eager). Each region ends where HF rounds to bf16 and the next op
reads that bf16 tensor (a residual add is not fused into the norm before it: fused, the compiler skips the bf16
rounding of the norm output). The layer norms are a custom autograd function that replays the eager autograd op
sequence of Gemma3RMSNorm (forward and the derivatives.yaml backward formulas), with the element-wise chains compiled
and the two reductions of the backward eager: on the device it equals eager bitwise in the output and in both
gradients (as one compiled region with an AOTAutograd backward, 2.6e-5 of the outputs and of the input gradients
differ from eager).

Parts (comma list):
  norm  every RMSNorm of the decoder layers (input, post-attention, pre- and post-feedforward) and the final norm
  norm2 the same norms with larger regions on the bf16 input (instead of norm): forward mean_sq_b | norm_out (the
        x.float() cast and rsqrt_eps inside the regions; x, not x.float(), saved for the backward), backward
        norm2_bwd_a | the two sum_to_size reductions eager | norm2_bwd_b (rsqrt's derivative, the second xf path
        and x.float()'s backward cast inside). The graph boundaries sit where a fused reduction would change bits
        (a reduction and the ops that consume its result in one graph): equal to eager bitwise on the device in the
        output and both gradients (checked on single-core tests with outlier-channel inputs)
  qk    attention: q norm, k norm and RoPE on q and k, in the projections' [batch, seq, heads, head_dim] layout
  act   MLP: gelu_tanh(gate) * up
  act2  the same product as a custom autograd function (instead of act): the forward region saves only gate and up,
        the backward region recomputes the activation and replays eager autograd (mul backward, gelu_backward);
        equal to eager bitwise
"""

from __future__ import annotations

import types

import torch
import torch.nn.functional as F

PARTS = ("norm", "norm2", "qk", "act", "act2")
EXCLUSIVE = (("norm", "norm2"), ("act", "act2"))


def rms_norm(x, w, eps: float):
    """Gemma3RMSNorm.forward with weight w."""
    out = x.float()
    out = out * torch.rsqrt(out.pow(2).mean(-1, keepdim=True) + eps)
    out = out * (1.0 + w.float())
    return out.type_as(x)


def mean_sq(xf):
    """Gemma3RMSNorm on the fp32 input xf: mean of squares over the last dim."""
    return xf.pow(2).mean(-1, keepdim=True)


def rsqrt_eps(ms, eps: float):
    return torch.rsqrt(ms + eps)


def norm_scale(xf, r, w, dtype: torch.dtype):
    """(xf * r) * (1 + w), cast to the input dtype."""
    return ((xf * r) * (1.0 + w.float())).to(dtype)


def norm_bwd_a(gy, xf, r, w):
    """Backward, element-wise part 1 (as eager autograd): the cast back to fp32, then the products of the two mul
    backwards: gradient of the w path before its reduction, of the r path before its reduction, and xf's direct part."""
    go2 = gy.float()
    o1 = xf * r
    go1 = go2 * (1.0 + w.float())
    return go2 * o1, go1 * xf, go1 * r


def norm_bwd_b(ga, xf, gxa, n: float):
    """Backward, element-wise part 2: mean_backward (expand, / n), pow_backward (grad * (2 * xf^1)) and the sum of the
    two gradient paths of xf."""
    return gxa + (ga.expand(xf.shape) / n) * (2.0 * xf.pow(1.0))


class _RMSNorm(torch.autograd.Function):
    """Gemma3RMSNorm.forward on xf = x.float() with the eager autograd backward, region by region."""

    @staticmethod
    def forward(ctx, xf, w, eps, fused, dtype):
        r = fused.rsqrt_eps(fused.mean_sq(xf), eps)
        ctx.save_for_backward(xf, r, w)
        ctx.fused = fused
        return fused.norm_scale(xf, r, w, dtype)

    @staticmethod
    def backward(ctx, gy):
        xf, r, w = ctx.saved_tensors
        w = w.detach()  # a Parameter or a plain tensor, depending on how it was saved: one Dynamo guard set
        f = ctx.fused
        t_w, t_r, gxa = f.norm_bwd_a(gy, xf, r, w)
        last = xf.dim() - 1
        gw = t_w.sum(tuple(range(last)), keepdim=True).view(w.shape).to(w.dtype)  # w path: sum_to_size, w.float()'s cast
        ga = (-0.5 * t_r.sum(last, keepdim=True)) * r.pow(3)  # r path: sum_to_size, then rsqrt's derivative
        return f.norm_bwd_b(ga, xf, gxa, float(xf.shape[-1])), gw, None, None, None


def mean_sq_b(x):
    """norm2: mean of squares of x.float() over the last dim, from the bf16 input (the cast is exact)."""
    return x.float().pow(2).mean(-1, keepdim=True)


def norm_out(x, ms, w, eps: float):
    """norm2: r = rsqrt(ms + eps) and the output (x.float() * r) * (1 + w) cast to x's dtype; returns (output, r)."""
    xf = x.float()
    r = torch.rsqrt(ms + eps)
    return ((xf * r) * (1.0 + w.float())).to(x.dtype), r


def norm2_bwd_a(gy, x, r, w):
    """norm2 backward part 1: the mul-backward products that feed the two reductions (w path, r path)."""
    xf = x.float()
    go2 = gy.float()
    o1 = xf * r
    go1 = go2 * (1.0 + w.float())
    return go2 * o1, go1 * xf


def norm2_bwd_b(gy, x, r, w, s, n: float):
    """norm2 backward part 2: rsqrt's derivative from the r-path sum s, mean_backward and pow_backward, the sum of the
    two gradient paths of xf (the direct one, go1 * r, recomputed as in part 1) and x.float()'s backward cast."""
    ga = (-0.5 * s) * r.pow(3)
    xf = x.float()
    go2 = gy.float()
    go1 = go2 * (1.0 + w.float())
    return (go1 * r + (ga.expand(xf.shape) / n) * (2.0 * xf.pow(1.0))).to(x.dtype)


class _RMSNormBf16(torch.autograd.Function):
    """norm2: Gemma3RMSNorm.forward on the input x (bf16 in training) with the eager autograd backward."""

    @staticmethod
    def forward(ctx, x, w, eps, fused):
        y, r = fused.norm_out(x, fused.mean_sq_b(x), w, eps)
        ctx.save_for_backward(x, r, w)
        ctx.fused = fused
        return y

    @staticmethod
    def backward(ctx, gy):
        x, r, w = ctx.saved_tensors
        w = w.detach()  # as in _RMSNorm
        f = ctx.fused
        t_w, t_r = f.norm2_bwd_a(gy, x, r, w)
        last = x.dim() - 1
        gw = t_w.sum(tuple(range(last)), keepdim=True).view(w.shape).to(w.dtype)  # w path: sum_to_size, w.float()'s cast
        s = t_r.sum(last, keepdim=True)  # r path: sum_to_size
        return f.norm2_bwd_b(gy, x, r, w, s, float(x.shape[-1])), gw, None, None


def _rotate_half(x):
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2:]
    return torch.cat((-x2, x1), dim=-1)


def qk_norm_rope(q, k, wq, wk, cos, sin, eps_q: float, eps_k: float):
    """q, k [batch, seq, heads, head_dim] -> q_norm / k_norm, then RoPE (cos, sin [batch, seq, head_dim])."""
    q = rms_norm(q, wq, eps_q)
    k = rms_norm(k, wk, eps_k)
    cos = cos.unsqueeze(2)
    sin = sin.unsqueeze(2)
    q = (q * cos) + (_rotate_half(q) * sin)
    k = (k * cos) + (_rotate_half(k) * sin)
    return q, k


def gelu_tanh_mul(g, u):
    """Gemma3MLP's act_fn(gate) * up with gelu_pytorch_tanh."""
    return F.gelu(g, approximate="tanh") * u


def gelu_tanh_mul_bwd(gh, g, u):
    """act2 backward as eager autograd: the mul backward's two products (the activation recomputed from g, as the
    forward rounded it), then gelu_backward."""
    a = F.gelu(g, approximate="tanh")
    return torch.ops.aten.gelu_backward(gh * u, g, approximate="tanh"), gh * a


class _GeluTanhMul(torch.autograd.Function):
    """act2: gelu_tanh(g) * u; saves g and u only (no activation output) for the backward region."""

    @staticmethod
    def forward(ctx, g, u, fused):
        ctx.save_for_backward(g, u)
        ctx.fused = fused
        return fused.gelu_tanh_mul(g, u)

    @staticmethod
    def backward(ctx, gh):
        g, u = ctx.saved_tensors
        dg, du = ctx.fused.gelu_tanh_mul_bwd(gh, g, u)
        return dg, du, None


class Fused:
    """The (compiled) functions in use; backend 'eager' runs them uncompiled."""

    def __init__(self, backend: str):
        self.backend = backend
        fns = {"mean_sq": mean_sq, "rsqrt_eps": rsqrt_eps, "norm_scale": norm_scale, "norm_bwd_a": norm_bwd_a,
               "norm_bwd_b": norm_bwd_b, "qk_norm_rope": qk_norm_rope, "gelu_tanh_mul": gelu_tanh_mul,
               "mean_sq_b": mean_sq_b, "norm_out": norm_out, "norm2_bwd_a": norm2_bwd_a, "norm2_bwd_b": norm2_bwd_b,
               "gelu_tanh_mul_bwd": gelu_tanh_mul_bwd}
        for name, fn in fns.items():
            if backend != "eager":
                fn = torch.compile(fn, backend=backend, dynamic=False, fullgraph=True)
            setattr(self, name, fn)

    def rms_norm(self, x, w, eps: float):
        """Gemma3RMSNorm.forward: x.float() eager, then _RMSNorm (its x.float() backward casts the gradient)."""
        return _RMSNorm.apply(x.float(), w, eps, self, x.dtype)

    def rms_norm2(self, x, w, eps: float):
        """norm2: Gemma3RMSNorm.forward as _RMSNormBf16 (x.float() inside the regions)."""
        return _RMSNormBf16.apply(x, w, eps, self)


def _attn_forward(self, hidden_states, position_embeddings=None, attention_mask=None, cache=None, **kwargs):
    """Gemma3Attention.forward (no KV cache) with q/k norm + RoPE in one fused region."""
    from transformers.models.gemma3.modeling_gemma3 import ALL_ATTENTION_FUNCTIONS, eager_attention_forward

    if cache is not None:
        raise ValueError("compile_layers qk: training only (no KV cache)")
    input_shape = hidden_states.shape[:-1]
    hidden_shape = (*input_shape, -1, self.head_dim)
    q = self.q_proj(hidden_states).view(hidden_shape)
    k = self.k_proj(hidden_states).view(hidden_shape)
    v = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
    cos, sin = position_embeddings
    q, k = self._fused.qk_norm_rope(q, k, self.q_norm.weight, self.k_norm.weight, cos, sin, self.q_norm.eps,
                                    self.k_norm.eps)
    attention_interface = ALL_ATTENTION_FUNCTIONS.get_interface(self.config._attn_implementation,
                                                                eager_attention_forward)
    out, weights = attention_interface(self, q.transpose(1, 2), k.transpose(1, 2), v, attention_mask,
                                       dropout=self.attention_dropout if self.training else 0.0,
                                       scaling=self.scaling, sliding_window=self.sliding_window, **kwargs)
    out = out.reshape(*input_shape, -1).contiguous()
    return self.o_proj(out), weights


def _mlp_forward(self, x):
    """Gemma3MLP.forward with gelu_tanh(gate) * up in one fused region."""
    return self.down_proj(self._fused.gelu_tanh_mul(self.gate_proj(x), self.up_proj(x)))


def _mlp2_forward(self, x):
    """Gemma3MLP.forward with gelu_tanh(gate) * up as _GeluTanhMul (act2)."""
    return self.down_proj(_GeluTanhMul.apply(self.gate_proj(x), self.up_proj(x), self._fused))


def _norm_forward(self, x):
    return self._fused.rms_norm(x, self.weight, self.eps)


def _norm2_forward(self, x):
    return self._fused.rms_norm2(x, self.weight, self.eps)


# --- vocab-parallel cross-entropy (--compile_loss; trainer/model.py _VocabParallelCEFused) -----------------------
# Element-wise chains of _VocabParallelCE on the lm_head output in its own dtype (bf16 in training), with the cast to
# at least float32 inside the regions. The reductions whose order matters (sum of the exponentials) and the target
# scatter stay eager; on the device each region equals the eager ops bitwise.


def ce_amax(x):
    """Row max of the logits after the cast (amax is exact in any order)."""
    return x.to(torch.promote_types(x.dtype, torch.float32)).amax(dim=-1)


def ce_exp(x, m):
    """exp(logits - row max) in the max's dtype."""
    return torch.exp(x.to(m.dtype) - m.unsqueeze(-1))


def ce_tgt(x, tl, local, dtype: torch.dtype):
    """The target logit (cast after the gather; exact) where the target is in this rank's rows, else 0."""
    return torch.where(local, torch.gather(x, 1, tl.unsqueeze(-1)).squeeze(-1).to(dtype),
                       torch.zeros((), dtype=dtype, device=x.device))


def ce_grad(ex, gc, dtype: torch.dtype):
    """Logits gradient ex * (g * coef) cast to the logits' dtype (the target column is written separately)."""
    return (ex * gc.unsqueeze(-1)).to(dtype)


class FusedLoss:
    """The (compiled) cross-entropy functions; backend 'eager' runs them uncompiled."""

    def __init__(self, backend: str):
        self.backend = backend
        for name, fn in {"ce_amax": ce_amax, "ce_exp": ce_exp, "ce_tgt": ce_tgt, "ce_grad": ce_grad}.items():
            if backend != "eager":
                fn = torch.compile(fn, backend=backend, dynamic=False, fullgraph=True)
            setattr(self, name, fn)


def parse_parts(spec: str) -> tuple[str, ...]:
    parts = tuple(p for p in (s.strip() for s in spec.split(",")) if p)
    bad = [p for p in parts if p not in PARTS]
    if bad or len(set(parts)) != len(parts):
        raise ValueError(f"--compile_layers {spec!r}: expected a comma list of {PARTS}")
    both = [e for e in EXCLUSIVE if all(p in parts for p in e)]
    if both:
        raise ValueError(f"--compile_layers {spec!r}: {both[0][0]} and {both[0][1]} are alternatives (one of them)")
    return parts


def install(model, parts, backend: str) -> Fused | None:
    """Route the decoder layers (and the final norm) of a Gemma3ForCausalLM through the fused functions.

    Instance-level forward overrides of the norms, attention and MLP modules: module hooks (sequence parallel, FSDP,
    TP) stay where they are, and the decoder layers keep their class forward (with its activation checkpointing)."""
    if not parts:
        return None
    if model.config.hidden_activation != "gelu_pytorch_tanh":
        raise ValueError(f"compile_layers: hidden_activation {model.config.hidden_activation} not supported")
    import torch._dynamo

    # one guard set per function and shape; the 48 layers share them (weights are graph inputs)
    torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 64)
    fused = Fused(backend)
    norm_fwd = _norm_forward if "norm" in parts else _norm2_forward if "norm2" in parts else None
    mlp_fwd = _mlp_forward if "act" in parts else _mlp2_forward if "act2" in parts else None
    for layer in model.model.layers:
        if norm_fwd is not None:
            for norm in (layer.input_layernorm, layer.post_attention_layernorm, layer.pre_feedforward_layernorm,
                         layer.post_feedforward_layernorm):
                norm._fused = fused
                norm.forward = types.MethodType(norm_fwd, norm)
        if "qk" in parts:
            layer.self_attn._fused = fused
            layer.self_attn.forward = types.MethodType(_attn_forward, layer.self_attn)
        if mlp_fwd is not None:
            layer.mlp._fused = fused
            layer.mlp.forward = types.MethodType(mlp_fwd, layer.mlp)
    if norm_fwd is not None:
        model.model.norm._fused = fused
        model.model.norm.forward = types.MethodType(norm_fwd, model.model.norm)
    return fused
