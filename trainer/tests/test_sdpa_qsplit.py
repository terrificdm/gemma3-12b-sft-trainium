"""--sdpa_qsplit 1 (SDPA in two query halves, trainer/attention.py): the same outputs and gradients as one HF sdpa
call on the trainer's causal packed masks (float64), and float64 parity of training with the unsharded reference."""

import random
import types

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
])
def test_sdpa_qsplit_matches_unsharded_fp64(tiny, refs, name, nproc, tp, mb, extra):  # noqa: F811
    out = tiny["root"] / f"qs_{name}"
    _run(tiny, f"qs_{name}", nproc, ["--tp", tp, "--micro_batch", mb, "--no_mixed_precision", "--loss_norm", "token",
                                     "--sdpa_qsplit", 1, *extra], out)
    _compare(f"qs_{name}", tiny, refs["token"], out, tol_grad=1e-11, tol_param=1e-9)
