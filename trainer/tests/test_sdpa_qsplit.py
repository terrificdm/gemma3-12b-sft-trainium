"""--sdpa_qsplit 1 (SDPA in two query halves, trainer/attention.py): the same outputs and gradients as one HF sdpa
call on the trainer's causal packed masks (float64), and float64 parity of training with the unsharded reference.
--attn_recompute_cache 1 (attention outputs kept for the checkpoint recompute): cached vs uncached through a
checkpointed layer, the FIFO bookkeeping and its errors, and training parity with the unsharded reference."""

import random
import types
import weakref

import pytest
import torch

from trainer.data import attention_masks
from trainer.tests.test_parity_dist import _compare, _run, refs  # noqa: F401  (refs: unsharded fp64 references)


def _rows(seed, B=3, L=96):
    """Random packs: segment ids counting up from 0 along each row, optional trailing padding segment."""
    rng = random.Random(seed)
    seg = torch.zeros(B, L, dtype=torch.long)
    for b in range(B):
        pos, s = 0, 0
        while pos < L:
            n = min(rng.choice([1, 2, 3, 7, 15, 40, 96]), L - pos)
            seg[b, pos:pos + n] = s
            pos, s = pos + n, s + 1
    return seg


@pytest.mark.parametrize("L,window", [(96, None), (96, 16), (95, 7), (64, 1024)])
def test_sdpa_qsplit_matches_sdpa_fp64(L, window):
    from transformers.integrations.sdpa_attention import sdpa_attention_forward

    from trainer.attention import sdpa_qsplit_forward

    g = torch.Generator().manual_seed(L)
    B, H, Hkv, d = 3, 4, 2, 8
    module = types.SimpleNamespace(num_key_value_groups=H // Hkv, is_causal=True)
    for seed in range(4):
        seg = _rows(seed, B=B, L=L)
        for name, mask in attention_masks(seg, window).items():
            qkv = [torch.randn(B, h, L, d, generator=g, dtype=torch.float64, requires_grad=True) for h in (H, Hkv, Hkv)]
            dy = torch.randn(B, L, H, d, generator=g, dtype=torch.float64)
            outs, grads = [], []
            for fn in (sdpa_attention_forward, sdpa_qsplit_forward):
                o, _ = fn(module, *qkv, mask, dropout=0.0, scaling=d ** -0.5, sliding_window=window)
                outs.append(o)
                grads.append(torch.autograd.grad(o, qkv, dy))
            assert outs[1].shape == outs[0].shape == (B, L, H, d)
            assert torch.allclose(outs[1], outs[0], rtol=0, atol=1e-13), (seed, name)
            for a, b in zip(grads[1], grads[0]):
                assert torch.allclose(a, b, rtol=0, atol=1e-12), (seed, name)


def test_sdpa_qsplit_rejects_missing_mask():
    from trainer.attention import sdpa_qsplit_forward

    q = torch.zeros(1, 2, 8, 4)
    with pytest.raises(TypeError):
        sdpa_qsplit_forward(types.SimpleNamespace(num_key_value_groups=1), q, q, q, None)


@pytest.mark.parametrize("name,nproc,tp,mb,extra", [
    ("dp2_tp2", 4, 2, 2, []),
    ("dp2_tp4_mb4_sp", 8, 4, 4, ["--sequence_parallel", 1]),
    ("dp2_tp2_cache", 4, 2, 2, ["--attn_recompute_cache", 1]),
    ("dp2_tp4_mb4_sp_cache", 8, 4, 4, ["--sequence_parallel", 1, "--attn_recompute_cache", 1]),
    ("dp2_tp2_mod", 4, 2, 2, ["--masks_on_device", 1]),
    ("dp2_tp4_mb4_sp_cache_mod", 8, 4, 4, ["--sequence_parallel", 1, "--attn_recompute_cache", 1,
                                          "--masks_on_device", 1]),
])
def test_sdpa_qsplit_matches_unsharded_fp64(tiny, refs, name, nproc, tp, mb, extra):  # noqa: F811
    out = tiny["root"] / f"qs_{name}"
    _run(tiny, f"qs_{name}", nproc, ["--tp", tp, "--micro_batch", mb, "--no_mixed_precision", "--loss_norm", "token",
                                     "--sdpa_qsplit", 1, *extra], out)
    _compare(f"qs_{name}", tiny, refs["token"], out, tol_grad=1e-11, tol_param=1e-9)


# --- attention-output cache for the checkpoint recompute (--attn_recompute_cache 1) ----------------------------------


class _AttnMod(torch.nn.Module):
    num_key_value_groups = 2

    def __init__(self, cache):
        super().__init__()
        self.attn_recompute_cache = cache
        self._attn_cache = []
        self._attn_bufs = []


def _toy_layer(seed, B=3, L=96, H=4, Hkv=2, d=8, hidden=16):
    g = torch.Generator().manual_seed(seed)
    w = {n: torch.randn(h * d, hidden, generator=g, dtype=torch.float64) * hidden ** -0.5
         for n, h in (("q", H), ("k", Hkv), ("v", Hkv))}
    w["o"] = torch.randn(hidden, H * d, generator=g, dtype=torch.float64) * (H * d) ** -0.5
    x = torch.randn(B, L, hidden, generator=g, dtype=torch.float64)
    dy = torch.randn(B, L, hidden, generator=g, dtype=torch.float64)
    return w, x, dy


def _run_toy(cache, w, x, dy, mask, H=4, Hkv=2, d=8, tamper=None, mod=None, check_freed=True):
    from torch.utils.checkpoint import checkpoint

    from trainer.attention import sdpa_qsplit_forward

    B, L, _ = x.shape
    mod = mod or _AttnMod(cache)
    params = {n: t.clone().requires_grad_() for n, t in w.items()}
    xi = x.clone().requires_grad_()

    def block(x, mask):
        q = torch.nn.functional.linear(x, params["q"]).view(B, L, H, d).transpose(1, 2)
        k = torch.nn.functional.linear(x, params["k"]).view(B, L, Hkv, d).transpose(1, 2)
        v = torch.nn.functional.linear(x, params["v"]).view(B, L, Hkv, d).transpose(1, 2)
        a, _ = sdpa_qsplit_forward(mod, q, k, v, mask, dropout=0.0, scaling=d ** -0.5)
        return x + torch.nn.functional.linear(a.reshape(B, L, H * d), params["o"])

    y = checkpoint(block, xi, mask, use_reentrant=False)
    n_fwd = len(mod._attn_cache)
    if tamper is not None:
        tamper(mod._attn_cache)
    y.backward(dy)
    # after the backward only the module's persistent buffers hold the cached outputs, although y (and so the graph)
    # is still referenced: dropping the buffers frees them
    assert len(mod._attn_bufs) == (2 if cache else 0)
    if check_freed:
        cached = [weakref.ref(b[0]) for b in mod._attn_bufs]
        mod._attn_bufs = []
        assert all(r() is None for r in cached)
    return y.detach(), {"x": xi.grad, **{n: p.grad for n, p in params.items()}}, n_fwd, len(mod._attn_cache)


@pytest.mark.parametrize("L,window", [(96, None), (96, 16), (95, 7)])
def test_attn_recompute_cache_matches_uncached_fp64(L, window):
    """Checkpointed toy layer (q/k/v projections, sdpa_qsplit, o projection): cached vs uncached outputs and every
    gradient (float64); the forward caches the two qsplit halves and the recompute consumes both."""
    for seed in range(3):
        seg = _rows(seed, B=3, L=L)
        w, x, dy = _toy_layer(seed, L=L)
        for name, mask in attention_masks(seg, window).items():
            y0, g0, n0, _ = _run_toy(False, w, x, dy, mask)
            y1, g1, n1, n1_after = _run_toy(True, w, x, dy, mask)
            assert (n0, n1, n1_after) == (0, 2, 0), (n0, n1, n1_after)
            assert torch.allclose(y1, y0, rtol=0, atol=1e-13), (seed, name)
            for k in g0:
                assert torch.allclose(g1[k], g0[k], rtol=0, atol=1e-12), (seed, name, k)


def test_attn_recompute_cache_errors_without_or_with_wrong_entry():
    seg = _rows(0, B=3, L=96)
    mask = attention_masks(seg, None)["full_attention"]
    w, x, dy = _toy_layer(0)
    with pytest.raises(RuntimeError, match="recompute without a cached attention output"):
        _run_toy(True, w, x, dy, mask, tamper=lambda fifo: fifo.clear())

    def wrong(fifo):
        out, lse, aux = fifo[0]
        fifo[0] = (out[:, :, :-1], lse, aux)

    with pytest.raises(RuntimeError, match="attn_recompute_cache: cached output"):
        _run_toy(True, w, x, dy, mask, tamper=wrong)


def test_attn_recompute_cache_buffers_reused():
    """Two forward / backward passes through the same module reuse its two persistent buffer slots (same tensors)
    and give the same results; a new shape replaces a slot."""
    from trainer.attention import _persist

    bufs = []
    a = torch.ones(2, 3)
    first = _persist(bufs, 1, a)
    assert bufs[0] is None and torch.equal(first[0], a)
    assert _persist(bufs, 1, a * 2)[0] is first[0] and torch.equal(first[0], a * 2)  # same slot reused
    assert _persist(bufs, 1, torch.ones(3, 2))[0] is not first[0]  # new shape: new slot
    seg = _rows(1, B=3, L=96)
    mask = attention_masks(seg, 16)["sliding_attention"]
    w, x, dy = _toy_layer(1)
    ref = _run_toy(False, w, x, dy, mask)
    mod, slots = _AttnMod(True), None
    for _ in range(2):
        y, g, n_fwd, n_after = _run_toy(True, w, x, dy, mask, mod=mod, check_freed=False)
        assert (n_fwd, n_after) == (2, 0)
        now = [s[0] for s in mod._attn_bufs]
        assert slots is None or all(a is b for a, b in zip(now, slots))
        slots = now
        assert torch.allclose(y, ref[0], rtol=0, atol=1e-13)
        for k in g:
            assert torch.allclose(g[k], ref[1][k], rtol=0, atol=1e-12), k


@pytest.mark.parametrize("L,window", [(96, None), (96, 16), (95, 7)])
@pytest.mark.parametrize("cache", [False, True])
def test_qsplit_bias_mask_path_matches_bool_fp64(L, window, cache):
    """sdpa_qsplit_forward with the precomputed QSplitMask (--masks_on_device) vs the bool mask: same outputs and
    gradients (float64), with and without the recompute cache (through the checkpointed toy layer)."""
    from trainer.data import qsplit_bias_masks

    for seed in range(3):
        seg = _rows(seed, B=3, L=L)
        w, x, dy = _toy_layer(seed, L=L)
        qm = qsplit_bias_masks(seg, window, torch.float64)
        for name, mask in attention_masks(seg, window).items():
            y0, g0, _, _ = _run_toy(cache, w, x, dy, mask)
            y1, g1, _, after = _run_toy(cache, w, x, dy, qm[name])
            assert after == 0
            assert torch.allclose(y1, y0, rtol=0, atol=1e-13), (seed, name)
            for k in g0:
                assert torch.allclose(g1[k], g0[k], rtol=0, atol=1e-12), (seed, name, k)
