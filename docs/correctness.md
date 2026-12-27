# Correctness

## What is trained

| Item | Choice |
|---|---|
| Model | `google/gemma-3-12b-pt`, text part only: the `language_model` tensors of the multimodal checkpoint as a `Gemma3ForCausalLM` (11.77 B parameters); vision tower and projector dropped; full 262,208-token vocabulary; the embedding is tied to lm_head and trained |
| Prompt | Gemma 3 chat template (`<bos><start_of_turn>user\n...<end_of_turn>\n<start_of_turn>model\n`), the same as LLaMA-Factory's `gemma3` template with no system prompt |
| Supervised tokens | the response only: the translation, `<end_of_turn>` and the newline after it |
| Overlong samples | truncated with LLaMA-Factory's single-turn rule at 2,047 tokens (none in the default data) |
| Loss | global token mean: per step, the sum of the cross-entropies of all supervised tokens over every DP group and micro-batch, divided by their number (TP replicas counted once) |
| Packing | samples are packed into 2,048-token rows; each sample attends only to itself (block-diagonal causal mask), its positions restart at 0, and on the local (sliding-window) layers it attends to at most the previous 1,024 tokens; the global layers keep Gemma 3's linear RoPE scaling (factor 8). The result for a packed sample is therefore the same as for the sample alone |

## Checks in this repository

| Check | Command | What it shows |
|---|---|---|
| CPU tests (139 tests, about 16 minutes) | `bash trainer/tests/run_cpu_tests.sh` | On a tiny random Gemma 3 (same structure: sliding and global layers, GQA, q/k norms, tied embedding): sharded training (FSDP2 x TP, sequence parallel, vocabulary parallel, fused regions, query-split SDPA, supervised-only loss chunks, the attention backward of `--attn_bwd varlen` with its CPU reference, every micro-batch split) matches an unsharded HF float64 reference in loss, gradients and parameters; packed rows match per-sample computation; the token-mean loss matches an independent reference; resume from a checkpoint continues bitwise; the HF export reloads. For the custom attention backward kernel: its tile tables equal those of an independent reference builder, and the kernel run in the NKI CPU simulator matches an FP64 backward |
| Isolation check on the device (about 1 minute) | `bash scripts/isolation_check.sh` | With 2 real layers of the 12B model (one local, one global) in FP32 and the attention of `--config final` (with the custom backward kernel; `--config baseline` checks the default SDPA path): packed real samples give the same loss and gradients as each sample alone, and a control without isolation differs clearly |
| Kernel check on the device (about 1 minute) | `bash scripts/kernel_check.sh` | With the attention shapes of one TP rank at the training micro-batch (7 rows x 2,048 tokens, bf16) and synthetic packed rows, full and sliding masks: the gradients of the custom backward kernel are as close to an FP64 reference as those of the SDPA backward (relative L2 error within 1.1x), and a repeated call gives bitwise the same gradients |
| Same tokens as LLaMA-Factory (optional) | `scripts/llamafactory/tokenize_lf.py`, then `prepare_data.py compare` | The tokenization of `prepare_data.py` is identical to LLaMA-Factory 0.9.4's `gemma3` template, sample by sample |
| Reproducibility | two runs of `scripts/train.sh` with the same data | On the same SDK and instance type the loss and gradient norm of every step are bitwise identical between runs |

## Notes

- **BF16 gradients of a packed sample are not bitwise those of the sample alone.** Moving a sample to another
  position in a row changes the order of BF16 accumulations, and through 48 layers the element-wise gradient
  difference can reach tens of percent on real long text, while the loss agrees to about 1e-4 and FP32 agrees to
  about 1e-7. Compare BF16 runs by loss curves, not by element-wise gradients.
- **The custom attention backward changes rounding.** `--attn_bwd varlen` computes the same gradients as the SDPA
  backward from the same forward, but accumulates in FP32 in another order (the FlashAttention-2 backward: first D =
  rowsum(dO x O), then dS = P (dP - D)). In BF16 its error against an FP64 reference is the same as the SDPA
  backward's for dq and lower for dk and dv (kernel check). In FP32 it can be higher than the SDPA backward's, most
  where one attention weight is close to 1 inside a very short sample (dP - D then cancels most of the digits); that
  is still far below the BF16 rounding of training. BF16 runs with and without the kernel differ like any two runs
  with a different summation order: compare them by loss curves and evaluation. On the default data, one epoch with
  the SDPA backward (`bash scripts/train.sh -- --attn_bwd sdpa`, everything else as in `--config final`) against one
  with the kernel: mean training loss over the last 10 steps 0.7348 against 0.7352 (largest difference at a single
  step 2.5%, at step 9), held-out loss 0.722 against 0.721, and BLEU on the four test sets within 1.0 of each other
  (100 sentences per set and direction).
- **FP32 with the full vocabulary on 64 ranks** hung at the first step in our tests. The isolation check therefore
  uses a compact vocabulary (only the token ids that the checked samples use).
- **Other SDK versions**: on another Neuron SDK or driver the BF16 numbers can change slightly; re-run the checks.
