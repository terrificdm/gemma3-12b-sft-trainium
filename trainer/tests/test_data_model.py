"""Single-process CPU tests: batches, masks, sample isolation vs HF's own masks, chunked loss, weight decay, clip."""

import json
import os
import subprocess

import pytest
import torch

import trainer.tests.fp64_entry  # noqa: F401  (float64 RMSNorm for tight comparisons)
from trainer.data import (attention_masks, load_export, pack_samples, packed_batch, padded_batch,
                          step_loss_weights)
from trainer.model import Gemma3ForSFT, decay_parameter_names, load_config
from trainer.dist_utils import clip_grad_norm


def _hf_model(path, cls=None):
    from transformers import Gemma3ForCausalLM

    m = (cls or Gemma3ForCausalLM).from_pretrained(path, dtype=torch.float64)
    m.config.use_cache = False
    return m.eval()


def test_padded_batch_and_weights(tiny):
    s = load_export(tiny["data"])[:8]
    for mode in ("token", "sample"):
        w = step_loss_weights(s, mode)
        b = padded_batch(s, w, 32, 0)
        # The weights of a step always sum to 1 over its supervised tokens.
        assert abs(b.loss_weights.sum().item() - 1.0) < 1e-12
        for r, smp in enumerate(s):
            n = len(smp.input_ids)
            assert b.input_ids[r, :n].tolist() == smp.input_ids and (b.input_ids[r, n:] == 0).all()
            assert b.position_ids[r, :n].tolist() == list(range(n))
            assert b.shift_labels[r, :n].tolist() == smp.labels[1:] + [-100]
            assert (b.shift_labels[r, n:] == -100).all() and (b.loss_weights[r, n:] == 0).all()
            assert int((b.loss_weights[r] > 0).sum()) == smp.n_supervised
    # sample mode: every sample's weights sum to 1 / S.
    w = step_loss_weights(s, "sample")
    b = padded_batch(s, w, 32, 0)
    assert torch.allclose(b.loss_weights.sum(1), torch.full((8,), 1 / 8, dtype=torch.float64))


def test_mask_rules_bruteforce():
    seg = torch.tensor([[0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2]])
    W = 3
    m = attention_masks(seg, W)
    for i in range(12):
        for j in range(12):
            same = seg[0, i] == seg[0, j]
            assert bool(m["full_attention"][0, 0, i, j]) == bool(same and j <= i)
            assert bool(m["sliding_attention"][0, 0, i, j]) == bool(same and j <= i and i - j < W)
    f = attention_masks(seg, W, torch.float32)
    assert (f["sliding_attention"] == 0).eq(m["sliding_attention"]).all()


def test_packing_order_and_positions(tiny):
    s = load_export(tiny["data"])
    packs = pack_samples(s, 64)
    assert [x.idx for p in packs for x in p] == [x.idx for x in s]  # order kept, nothing dropped
    assert all(sum(len(x.input_ids) for x in p) <= 64 for p in packs)
    b = packed_batch(packs[:2], 1.0, 64, 0)
    for r, p in enumerate(packs[:2]):
        pos = 0
        for x in p:
            n = len(x.input_ids)
            assert b.position_ids[r, pos:pos + n].tolist() == list(range(n))  # restart at 0 per sample
            assert b.shift_labels[r, pos + n - 1] == -100  # no loss across the sample boundary
            pos += n


@pytest.mark.parametrize("attn", ["sdpa", "eager"])
def test_packed_logits_equal_hf_per_sample(tiny, attn):
    """Isolation against an independent reference: HF's own causal + sliding masks on each sample alone."""
    model = _hf_model(tiny["model64"])
    model.config._attn_implementation = attn
    s = load_export(tiny["data"])[:12]
    assert max(len(x.input_ids) for x in s) > model.config.sliding_window  # the window matters
    packs = pack_samples(s, 64)
    b = packed_batch(packs, 1.0, 64, 0)
    mdt = torch.bool if attn == "sdpa" else torch.float64
    with torch.no_grad():
        out = model(input_ids=b.input_ids, position_ids=b.position_ids,
                    attention_mask=attention_masks(b.segment_ids, model.config.sliding_window, mdt)).logits
        ctrl = model(input_ids=b.input_ids).logits  # naive packing: causal over the whole pack
        worst = worst_ctrl = 0.0
        for r, p in enumerate(packs):
            pos = 0
            for x in p:
                n = len(x.input_ids)
                ref = model(input_ids=torch.tensor([x.input_ids])).logits[0]
                worst = max(worst, (out[r, pos:pos + n] - ref).abs().max().item())
                worst_ctrl = max(worst_ctrl, (ctrl[r, pos:pos + n] - ref).abs().max().item())
                pos += n
    # HF eager attention runs its softmax in float32, sdpa stays in float64.
    assert worst < (1e-10 if attn == "sdpa" else 1e-5), worst
    assert worst_ctrl > 1e-2, worst_ctrl


@pytest.mark.parametrize("chunk", [5, 64, 100000])
def test_chunked_loss_equals_hf_loss(tiny, chunk):
    s = load_export(tiny["data"])[:6]
    hf = _hf_model(tiny["model64"])
    ours = _hf_model(tiny["model64"], Gemma3ForSFT)
    ours.loss_chunk = chunk
    ours.train(), hf.train()
    b = padded_batch(s, step_loss_weights(s, "token"), 32, 0)
    labels = torch.full_like(b.input_ids, -100)  # unshifted HF labels
    for r, x in enumerate(s):
        labels[r, :len(x.labels)] = torch.tensor(x.labels)
    # Reference: full fp64 logits from HF, shifted cross-entropy, mean over all supervised tokens of the batch
    # (HF's own loss_function upcasts to float32, so it is computed here in float64).
    logits = hf(input_ids=b.input_ids).logits
    ref = torch.nn.functional.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]),
                                            labels[:, 1:].reshape(-1), ignore_index=-100)
    ref.backward()
    masks = attention_masks(b.segment_ids, ours.config.sliding_window)
    out = ours(b.input_ids, masks, b.position_ids, b.shift_labels, b.loss_weights)
    out[0].backward()
    assert abs(out[0].item() - ref.item()) < 1e-12 * ref.item()
    assert abs(out[1].item() / sum(x.n_supervised for x in s) - ref.item()) < 1e-12 * ref.item()
    gh = dict(hf.named_parameters())
    for n, p in ours.named_parameters():
        assert torch.allclose(p.grad, gh[n].grad, rtol=1e-10, atol=1e-14), n


def test_per_sample_mean_loss(tiny):
    s = load_export(tiny["data"])[:6]
    ours = _hf_model(tiny["model64"], Gemma3ForSFT)
    b = padded_batch(s, step_loss_weights(s, "sample"), 32, 0)
    out = ours(b.input_ids, attention_masks(b.segment_ids, ours.config.sliding_window), b.position_ids,
               b.shift_labels, b.loss_weights)
    means = []
    for x in s:
        bb = padded_batch([x], [1.0], 32, 0)
        o = ours(bb.input_ids, attention_masks(bb.segment_ids, 8), bb.position_ids, bb.shift_labels, bb.loss_weights)
        means.append(o[1].item() / x.n_supervised)
    assert abs(out[0].item() - sum(means) / len(means)) < 1e-12 * out[0].item()


NO_DECAY_457 = r"""
import json, sys, torch
from torch import nn
from transformers import Gemma3ForCausalLM, Gemma3TextConfig, __version__
from transformers.trainer_pt_utils import get_parameter_names
cfg = Gemma3TextConfig(vocab_size=307, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                       num_attention_heads=8, num_key_value_heads=4, head_dim=16)
m = Gemma3ForCausalLM(cfg)
# HF Trainer.get_decay_parameter_names (transformers 4.57.1)
pats = [r"bias", r"layernorm", r"rmsnorm", r"(?:^|\.)norm(?:$|\.)", r"_norm(?:$|\.)"]
print(json.dumps({"version": __version__, "decay": sorted(get_parameter_names(m, [nn.LayerNorm], pats))}))
"""


def test_weight_decay_groups_match_hf_trainer(tiny):
    from torch import nn
    from transformers.trainer_pt_utils import get_parameter_names

    m = _hf_model(tiny["model64"], Gemma3ForSFT)
    ours = decay_parameter_names(m)
    pats = [r"bias", r"layernorm", r"rmsnorm", r"(?:^|\.)norm(?:$|\.)", r"_norm(?:$|\.)"]
    names = {n for n, _ in m.named_parameters()}
    assert ours == set(get_parameter_names(m, [nn.LayerNorm], pats)) & names
    assert "model.embed_tokens.weight" in ours and not any("norm" in n for n in ours)
    # Independent check against transformers 4.57.1 (pinned by LLaMA-Factory 0.9.4) in its own venv, if installed.
    py = os.path.join(os.environ.get("LF_VENV", os.path.join(os.environ.get("GEMMA_ROOT", "/tmp"), "venvs/llamafactory")),
                      "bin/python")
    if not os.path.exists(py):
        pytest.skip("LLaMA-Factory venv not found")
    r = subprocess.run([py, "-c", NO_DECAY_457], capture_output=True, text=True, timeout=300,
                       env={"PATH": "/usr/bin:/bin", "HOME": os.environ.get("HOME", "/tmp")})
    assert r.returncode == 0, r.stderr[-2000:]
    ref = json.loads(r.stdout.strip().splitlines()[-1])
    assert ref["version"] == "4.57.1"
    ours2 = {n for n in ours if not n.startswith("model.layers.") or n.split(".")[2] in ("0", "1")}
    assert set(ref["decay"]) - {"lm_head.weight"} == ours2


def test_clip_matches_torch(tiny):
    s = load_export(tiny["data"])[:4]
    a = _hf_model(tiny["model64"], Gemma3ForSFT)
    b = _hf_model(tiny["model64"], Gemma3ForSFT)
    bt = padded_batch(s, step_loss_weights(s, "token"), 32, 0)
    for m in (a, b):
        m(bt.input_ids, attention_masks(bt.segment_ids, 8), bt.position_ids, bt.shift_labels, bt.loss_weights)[0].backward()
    norm, coef = clip_grad_norm(a, 0.5, None, use_fsdp=False)
    ref = torch.nn.utils.clip_grad_norm_(b.parameters(), 0.5)
    assert coef.item() < 1.0
    assert abs(norm.item() - ref.item()) < 1e-12 * ref.item()
    for (n, p), q in zip(a.named_parameters(), b.parameters()):
        assert torch.allclose(p.grad, q.grad, rtol=1e-12, atol=0), n


def test_load_config_text_only(tiny):
    c = load_config(tiny["model64"], "sdpa")
    assert c.model_type == "gemma3_text" and c.use_cache is False and c._attn_implementation == "sdpa"
