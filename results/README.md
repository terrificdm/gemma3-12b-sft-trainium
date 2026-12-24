# Results

Measured with this repository on one trn2.48xlarge with the software versions of the main [README](../README.md)
(Neuron SDK 2.34.0 DLAMI), the default data of `scripts/prepare_data.py` and the commands of the README. The
per-run reports written by `scripts/train.sh` are in [runs/](runs/); the per-step log of the one-epoch run is
[final-epoch_steps.csv](final-epoch_steps.csv); the evaluation is in [eval/](eval/).

## Data

`python scripts/prepare_data.py all` with the defaults (seed 1234, 200,000 pairs per direction, 500 held-out pairs
per direction):

| Item | Value |
|---|---|
| Archive | OPUS UNPC v1.0 en-zh (Moses), 1,535,707,641 bytes, sha256 `527313b09c3c4975c65c3424bb573da846f30b375aeb099117096e2c53769b2f` |
| Aligned lines in the corpus | 17,451,549 |
| Cleaning | 522,300 random line numbers drawn (1.3x what is needed); after cleaning and de-duplication, the first 400,000 pairs in that random order are the training samples and the following ones the held-out pairs. Repaired: 4,261 Chinese lines of GBK mojibake; 57,388 pairs changed by normalization (HTML entities, apostrophes, whitespace). Dropped: 40,987 failing the language checks, 491 too long or with an implausible length ratio, 205 unrepairable mojibake, 32,014 duplicates, 27 held-out candidates that overlap the training samples |
| Training samples | 400,000 (200,000 English→Chinese + 200,000 Chinese→English), none truncated |
| Held-out pairs | 500 + 500, disjoint from the training samples |
| Tokens | 34,245,335 non-padding, 13,924,327 supervised (the response tokens) |
| Packs | 16,774 rows of 2,048 tokens, fill 0.9969 (23.8 samples per row on average) |
| One epoch | 150 optimizer steps of 112 rows (the last step has 86 rows and 26 empty placeholder rows) |

The tokens of the LLaMA-Factory path (`scripts/llamafactory/tokenize_lf.py`, LLaMA-Factory 0.9.4) were identical to
those of `prepare_data.py` for all 400,000 samples, and packing them gave byte-identical arrays.

`packed/SHA256SUMS` of the default data (compare yours with `diff`; a different archive or tokenizer version shows up
here):

```
c78faca2829b39953abc9484feddb5c1e2cc8085dfe23bf1afea2819f6097f84  input_ids.npy
8b00b33ef7f4b1746666e878986bce7f5c041277690df14a3010b8b303f3957a  labels.npy
a9e8bbee41534d5ba54f8c8edaaad4edd2f9d02c3513c1612b4838ffcfda3c59  meta.json
efc40d19f5c5c083a82b99cc4c43e3fc568e3106c172392d7f87247bb467811c  packs.jsonl
ebd4f7f2ccbbd469039bac93af2bd28fd8178c259ff73a676fabbd29203baac4  position_ids.npy
f637c0e60f7d787bd5ab5d2e7dedea284ccf4890009cc18854706f53babd6af4  segment_ids.npy
```

## Training speed

Steady window: from step 6 to the last full step; tokens divided by the continuous wall-clock time of the window
(data loading, host-device transfer, forward/backward, collectives, optimizer and logging included).

| Run | Steps | Step time median / P95 (s) | Supervised tokens/s | Non-padding tokens/s | Device memory peak per logical core / per chip (GiB) |
|---|---:|---:|---:|---:|---:|
| `--config final`, run 1 ([report](runs/final-run1.md)) | 105 | 6.968 / 7.737 | 13,054 | 32,135 | 19.19 / 76.01 |
| `--config final`, run 2 ([report](runs/final-run2.md)) | 105 | 6.963 / 7.658 | 13,027 | 32,069 | 19.19 / 76.01 |
| `--config final`, one epoch + export ([report](runs/final-epoch.md)) | 150 | 6.962 / 7.685 | 13,062 | 32,126 | 21.23 / 84.22 (export included) |
| `--config baseline` ([report](runs/baseline-20.md)) | 20 | 33.337 / 33.688 | 2,793 | 6,896 | 18.49 / 72.66 |

- **Speed-up of the tuned configuration: 4.7x.** Over the same steps 6-20 (the same rows), the tuned run took
  106.3 s and the baseline 497.4 s: 13,064 against 2,793 supervised tokens/s.
- Device memory is measured with neuron-monitor (24 GiB per logical core, 96 GiB per chip). During training the
  tuned configuration peaks at 19.2 GiB per logical core; the HF export at the end of the epoch run raises the peak
  to 21.2 GiB.
- The baseline is the same training (same data order, loss and optimizer) with none of the tuning options. At step 1
  (same weights) the two agree to 2.7e-5 in loss and 1.3e-3 in gradient norm; afterwards the BF16 trajectories drift
  apart (loss within 3% over the 20 steps), as expected for a different reduction order.

## Time

| Item | Value |
|---|---|
| Compilation (first run of a configuration) | first step 92.2 s with an empty compile cache ([report](runs/final-cold.md)), 18.0 s with the cache: about 74 s of compilation |
| Start-up | torchrun and process-group initialization about 15 s; model build, sharding and weight loading 2-5 s (files in the page cache) |
| One epoch (150 steps, 400,000 samples) | training loop 1,064 s (17.7 min); whole job 1,119 s (18.7 min) including start-up and the HF export (21.9 s) |
| Baseline | first step 153.6 s with an empty compile cache; 33.3 s per step, an epoch would take about 83 minutes |

## Loss

One epoch with the tuned configuration (lr 1e-5 constant, global batch 112 rows): the training loss of each step is in
[final-epoch_steps.csv](final-epoch_steps.csv). Mean over steps 1-10: 1.084; over steps 141-150: 0.734. Step 1: 1.1636,
step 150: 0.7540. No non-finite or skipped steps. The rows are used in the stored pack order, so the per-step loss
also moves with the content of each step (for example its share of short samples); the held-out loss below is the
cleaner measure.

## Reproducibility

| Comparison | Result |
|---|---|
| Run 1 against run 2 (105 steps, same compile cache) | loss, token sum, gradient norm and clip coefficient of every step bitwise identical |
| Run 1 against the first 105 steps of the epoch run | bitwise identical |
| Cold run (empty compile cache, 10 steps) against run 1 | bitwise identical |
| Fresh clone (new `GEMMA_ROOT`, text checkpoint extracted again, data prepared again, empty compile cache), 5 steps, against run 1 | text checkpoint and `packed/` byte-identical; loss, gradient norm and clip coefficient of the 5 steps bitwise identical |

## Checks

| Check | Result |
|---|---|
| `trainer/tests/run_cpu_tests.sh` | 88 passed in 604 s |
| `scripts/isolation_check.sh` (107 real samples in 16 packs, 2-layer FP32 model) | packed vs one sample at a time: loss rel. difference 1.0e-7, gradient rel. L2 difference 1.35e-6, cosine 1.000000. Control without isolation: loss 3.1e-2, gradient 0.69, cosine 0.79. ISOLATION CHECK PASS |
| `prepare_data.py compare` against LLaMA-Factory 0.9.4 (venv built with `scripts/llamafactory/setup_venv.sh`) | RESULT IDENTICAL (offsets, input ids, labels of 400,000 samples) |
| `scripts/check_host.sh`; `scripts/verify_model.py` (the check at the end of `download_model.sh`) | HOST CHECK PASS; RESULT PASS (17 files, 1,065 tensors) |

## Translation quality

`scripts/eval_translation.py` with the defaults (CPU, BF16, greedy decoding, training prompt, 32 threads): held-out
loss over 200 + 200 held-out pairs; BLEU / chrF (sacrebleu) on the first 100 sentences of each set and direction.
Base: the `gemma-3-12b-pt` text model; fine-tuned: the HF export of the one-epoch run.

| Model | Held-out loss (en→zh / zh→en / all) | Held-out en→zh | Held-out zh→en | WMT22 en→zh | WMT22 zh→en | Stopped at `<end_of_turn>` |
|---|---:|---:|---:|---:|---:|---:|
| Base | 1.745 / 1.240 / 1.479 | 1.0 / 2.3 | 9.4 / 23.3 | 1.1 / 3.0 | 3.2 / 14.7 | 26 / 400 |
| Fine-tuned | 0.846 / 0.608 / 0.720 | 53.9 / 49.8 | 47.7 / 70.2 | 42.3 / 37.1 | 21.1 / 47.7 | 400 / 400 |

- The base model is a pre-trained model: with the translation prompt it mostly repeats the prompt or the source and
  runs to the token cap, so its BLEU is near zero. After one epoch every output stops at `<end_of_turn>`.
- The training data is UN documents only; the WMT22 sets are general domain (conversations, e-commerce, news), so they
  score lower than the held-out UN sentences, most of all Chinese→English.
- 100 sentences per set and direction is a small sample; treat the scores as a sanity check.
- Time on the trn2.48xlarge host CPU: 11.4 minutes for the fine-tuned model, 18.3 minutes for the base model (it
  always generates up to the cap).
- Files: [eval/report.md](eval/report.md) (output of `eval_translation.py report`) and
  [eval/samples.md](eval/samples.md) (the first three sentences of each set with both models' outputs).
