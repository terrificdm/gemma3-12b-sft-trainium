"""--grad_post_impl foreach (coalesced TP-replicated grad sync, foreach grad-norm clipping): float64 parity with the
unsharded reference, with and without sequence parallel (the non-SP path averages the non-partial replicated grads),
and the clipping function itself against torch.nn.utils.clip_grad_norm_."""

import pytest
import torch

from trainer.dist_utils import clip_grad_norm
from trainer.tests.test_data_model import _hf_model
from trainer.tests.test_parity_dist import _compare, _run, refs  # noqa: F401  (refs: unsharded fp64 references)


@pytest.mark.parametrize("name,nproc,tp,mb,extra", [
    ("dp2_tp2", 4, 2, 2, []),
    ("dp2_tp4_mb4_sp", 8, 4, 4, ["--sequence_parallel", 1]),
])
def test_grad_post_foreach_matches_unsharded_fp64(tiny, refs, name, nproc, tp, mb, extra):  # noqa: F811
    out = tiny["root"] / f"gp_{name}"
    _run(tiny, f"gp_{name}", nproc, ["--tp", tp, "--micro_batch", mb, "--no_mixed_precision", "--loss_norm", "token",
                                     "--grad_post_impl", "foreach", *extra], out)
    _compare(f"gp_{name}", tiny, refs["token"], out, tol_grad=1e-11, tol_param=1e-9)


def test_clip_foreach_matches_torch(tiny):
    from trainer.data import attention_masks, load_export, padded_batch, step_loss_weights
    from trainer.model import Gemma3ForSFT

    s = load_export(tiny["data"])[:4]
    a = _hf_model(tiny["model64"], Gemma3ForSFT)
    b = _hf_model(tiny["model64"], Gemma3ForSFT)
    bt = padded_batch(s, step_loss_weights(s, "token"), 32, 0)
    for m in (a, b):
        m(bt.input_ids, attention_masks(bt.segment_ids, 8), bt.position_ids, bt.shift_labels, bt.loss_weights)[0].backward()
    norm, coef = clip_grad_norm(a, 0.5, None, use_fsdp=False, impl="foreach")
    ref = torch.nn.utils.clip_grad_norm_(b.parameters(), 0.5)
    assert coef.item() < 1.0
    assert abs(norm.item() - ref.item()) < 1e-12 * ref.item()
    for (n, p), q in zip(a.named_parameters(), b.parameters()):
        assert torch.allclose(p.grad, q.grad, rtol=1e-12, atol=0), n
