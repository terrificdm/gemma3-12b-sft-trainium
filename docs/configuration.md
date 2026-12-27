# Configuration

`scripts/train.sh --config final` runs the tuned configuration; `--config baseline` runs the same training with
none of the tuning options (one pack per forward/backward, everything eager and replicated over tensor parallelism).
Both compute the same thing: the options change how the work is laid out, not the math. The options of the first
group (up to `--prefetch_batch 1`) were kept only after a short parity run against the untuned configuration (loss
and gradient norm of the first steps within BF16-level differences, or bitwise equal where the math is unchanged) and
after checking that device memory does not grow over the run. The options of the second group give bitwise the same
results as the configuration before them, except two that change only rounding: `--loss_supervised_only 1` (the
order of the loss sum) and `--attn_bwd varlen` (a custom attention backward kernel with FP32 accumulation; see
[correctness.md](correctness.md)).

## Layout

| Item | Value |
|---|---|
| Ranks | 64 (one per logical NeuronCore of a trn2.48xlarge at LNC=2) |
| Mesh | 16 data-parallel shards (FSDP2) x 4 tensor-parallel ranks; the 4 TP ranks of a group sit on one Trainium2 chip |
| Tensor parallelism | q/k/v/gate/up column-parallel, o/down row-parallel (DTensor `parallelize_module`) |
| Batch | 112 packs x 2,048 tokens per optimizer step; DP group d takes packs 7d .. 7d+6 of the step |
| Precision | BF16 compute; FP32 master weights, gradients reduced in FP32, FP32 AdamW states |
| Optimizer | AdamW, lr 1e-5 constant, betas (0.9, 0.999), eps 1e-8, weight decay 0.1 (none on norms and biases), clip 1.0 |
| Loss | `--loss_norm token`: sum of the token cross-entropies over all supervised tokens of the step / their count |
| Activation checkpointing | every decoder layer (`--config final`: all but the last 2, and the recompute reuses the attention output of the forward); the chunked loss is recomputed in the backward |
| Attention | PyTorch SDPA with explicit masks: block-diagonal causal (one block per packed sample), 1,024-token window on the local layers, positions restarting at 0 per sample. With `--config final` the backward is a custom NKI kernel that applies the same masks (`--attn_bwd varlen`) |

## Tuning options (`--config final`)

| Option | What it does | Why it helps |
|---|---|---|
| `--micro_batch 7` | Each DP group runs its 7 packs in one forward/backward instead of 7 | The parameter all-gathers, gradient reduce-scatters and the thousands of small kernel launches of a step are paid once instead of 7 times; the device is busy most of the step instead of waiting. The largest gain |
| `--root_rs_buffer persistent` | The reduce-scatter input of the root FSDP unit (the FP32 gradient of the tied 262k x 3,840 embedding, about 4 GB) is allocated once after loading and reused | At micro-batch 7 the caching allocator often cannot find a contiguous 4 GB block in fragmented memory; allocating it up front removes the allocation failures and retries |
| `--sequence_parallel 1` | The TP-replicated part of every layer (RMSNorms, residual adds, embedding, final norm, loss) runs on 1/4 of the tokens per TP rank; all-gather / reduce-scatter around attention and MLP replace the all-reduce | The four TP ranks no longer repeat the same element-wise work; activation memory drops. The second-largest gain |
| `--compile_layers norm2,qk,act2` | The element-wise chains inside each layer (RMSNorm, q/k norm + RoPE, GELU-tanh x up and their backward) run as small `torch.compile` regions | Fewer kernel launches and fewer HBM round trips. The regions are cut where HF rounds to BF16, and the norms replay the eager autograd sequence, so the results equal eager bitwise |
| `--adamw_impl foreach` | AdamW over lists of tensors | Fewer, larger optimizer kernels |
| `--loss_chunk 512` | lm_head + cross-entropy in chunks of 512 positions (the [tokens, 262k] logits are never materialized) | Fewer chunks, each adding the full lm_head weight gradient once |
| `--vocab_parallel 1` | The tied embedding / lm_head is split by vocabulary rows over the 4 TP ranks; vocabulary-parallel lookup and cross-entropy | Each TP rank computes the logits of its own quarter of the vocabulary; embedding memory and the root all-gather shrink by 4x |
| `--grad_post_impl foreach` | TP-replicated gradient sync and gradient clipping as one all-reduce per dtype and foreach norms | Replaces a per-parameter loop of small collectives |
| `--sdpa_qsplit 1` | SDPA in two query halves: the first half attends only the first half of the keys | Exact under causal masks (the first half never sees later keys); skips a quarter of the score and value work |
| `--layer_reshard_keep 48` | All 48 layers keep their gathered parameters from the forward to the backward (FSDP2 `reshard_after_forward=False`) | The backward does not all-gather the layer parameters again; fits in memory once the options above freed it |
| `--prefetch_batch 1` | A background thread builds the next step's CPU batches and attention masks during the current step | Hides host-side batch preparation |
| `--loss_supervised_only 1` | lm_head and cross-entropy run only on the loss chunks that hold supervised positions: each TP rank orders its positions supervised first, so the chunks keep their shape and the chunks without supervised positions are skipped | Only the responses are trained on (about 40% of the positions of the default data); the 262k-vocabulary projection of the prompts and padding is skipped |
| `--fb_sync 0` | The host does not wait for the device after the backward; it queues the gradient sync, clipping and AdamW while the backward still runs | Removes an idle gap between the backward and the optimizer |
| `--attn_recompute_cache 1` | Each layer keeps its attention output and logsumexp from the forward (persistent buffers of about 30 MB per layer and core) for the activation-checkpoint recompute | The recompute does not run attention again; same values |
| `--masks_on_device 1` | The segment ids are copied to the device and the masks are built there once per micro-batch, already in the additive form the SDPA op takes | No host-side masks to build and copy, no conversion in every SDPA call; same values |
| `--compile_loss 1` | The element-wise chains of the vocabulary-parallel cross-entropy (cast, row max, exp, target logit, logits gradient) run as `torch.compile` regions | Fewer kernel launches; same values |
| `--attn_bwd varlen` | The attention backward is a custom NKI kernel ([trainer/varlen_attn.py](../trainer/varlen_attn.py)) that starts from the cached forward output and logsumexp and visits only the 128 x 128 tiles inside a packed sample (and inside the window on the local layers); the forward stays SDPA. The per-sample key bounds are built on the host per micro-batch, in the prefetch thread | A row of the default data holds 23.8 samples on average: 5.7% of the causal query-key pairs lie inside a sample and the kernel visits 23% of the 128 x 128 tiles, while the SDPA backward computes all of them. The largest gain of the second group |
| `--gc_mode freeze` | Python's garbage collector: the objects that exist before the training loop and after steps 1 and 2 (mostly compile-time objects) are collected once and frozen; automatic collection stays on | Later automatic collections scan only the newer objects, so they are short; a long collection on one rank delays every rank at the next collective |
| `--act_ckpt_skip 2` | The last 2 decoder layers keep their activations instead of recomputing them in the backward | Two fewer layer recomputes per micro-batch; fits in memory with the options above |
| `TORCH_NEURONX_SEGMENT_ALLOCATOR_CONFIG=kMaxSplitSizeBytes=16777216,kMediumSegmentSize=16777216` | Caching-allocator settings | Without them device memory kept growing for the first steps of the run on some cores |

Options that were tried and not kept: collective/compute overlap with `TORCH_NEURONX_ENABLE_HOST_CC=1` (gradient-norm
difference above BF16 level and allocation failures), the NKI flash-attention kernel of the current Neuron kernel
library (faster, but its internal accumulation is at BF16 level, so gradients moved beyond the parity tolerance),
and compiling the residual add into the norm region (skips a BF16 rounding of HF and changes the gradients).

To train without the custom attention backward kernel, pass `bash scripts/train.sh -- --attn_bwd sdpa`: the trainer
keeps the last value of a repeated option, so this runs `--config final` with the SDPA backward.

## Other trainer options

`python -m trainer.train --help` lists every option. Useful ones:

| Option | Use |
|---|---|
| `--max_steps N` | Run the first N steps (`-1`: the full epoch; the last, partial step is filled with empty placeholder rows that carry no loss) |
| `--save_steps 50,100 --ckpt_dir DIR` / `--resume_from DIR/step_50` | Sharded resume checkpoints (torch.distributed.checkpoint) |
| `--export_hf DIR` | At the end, write a standard HF `Gemma3ForCausalLM` checkpoint (BF16 safetensors and tokenizer files) |
| `--loss_norm sample` | Mean over samples of each sample's token mean instead of the global token mean |
| `--steady_from N` | First step of the throughput window in summary.json (default 6) |
| `--device cpu` | Run on CPU with gloo (tests; any dp x tp) |
