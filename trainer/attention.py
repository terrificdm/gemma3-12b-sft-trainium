"""SDPA in two query halves for Gemma 3 on Neuron (--sdpa_qsplit 1).

  sdpa_qsplit  HF sdpa on the same dense bool masks, split by query halves: queries [0, L/2) against keys [0, L/2)
               only, queries [L/2, L) against all keys. Exact because every mask here is causal (j <= i), so the
               first half never attends keys >= L/2; skips a quarter of the score / PV work. Selected with
               build_model(sdpa_qsplit=True) (--sdpa_qsplit 1) on top of --attn sdpa.
Importing this module registers it with the HF AttentionInterface (trainer.model.build_model imports it).
"""

from __future__ import annotations

import torch


def sdpa_qsplit_forward(module, query, key, value, attention_mask, **kwargs):
    """HF sdpa_attention_forward in two query halves (see the module docstring); needs an explicit causal mask
    [B, 1, L, L] (the trainer's attention_masks), as the is_causal path of HF sdpa would crop the keys."""
    from transformers.integrations.sdpa_attention import sdpa_attention_forward

    if not isinstance(attention_mask, torch.Tensor):
        raise TypeError("sdpa_qsplit needs the dense causal mask of trainer.data.attention_masks")
    L = query.shape[2]
    s = L // 2
    if s == 0 or key.shape[2] != L or attention_mask.shape[-2:] != (L, L):
        raise ValueError(f"sdpa_qsplit expects self-attention over one length, got q {L}, k {key.shape[2]}, "
                         f"mask {tuple(attention_mask.shape)}")
    lo, _ = sdpa_attention_forward(module, query[:, :, :s], key[:, :, :s], value[:, :, :s],
                                   attention_mask[:, :, :s, :s], **kwargs)
    hi, _ = sdpa_attention_forward(module, query[:, :, s:], key, value, attention_mask[:, :, s:, :], **kwargs)
    return torch.cat([lo, hi], dim=1), None  # [B, L, H, d]


def register():
    from transformers import AttentionInterface

    AttentionInterface.register("sdpa_qsplit", sdpa_qsplit_forward)


register()
