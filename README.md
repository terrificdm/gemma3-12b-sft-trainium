# Gemma 3 12B full-parameter SFT on AWS Trainium2

[中文版](README_zh.md)

This repository trains [google/gemma-3-12b-pt](https://huggingface.co/google/gemma-3-12b-pt) (text part, all
11.77 B parameters) with full-parameter supervised fine-tuning on one AWS **trn2.48xlarge** (16 Trainium2 chips),
with native PyTorch on Neuron (torch-neuronx), FSDP2 and tensor parallelism. The example task is English-Chinese
translation on a public corpus, the [United Nations Parallel Corpus](https://opus.nlpl.eu/UNPC/corpus/version/UNPC);
any instruction data in the same format works.

Flow: launch the instance → set up the software → download the model → prepare the data → (optional) run the
checks → train → evaluate.

## Contents

- [Overview](#overview)
- [Prerequisites](#prerequisites)
- [Step 1. Set up the software](#step-1-set-up-the-software)
- [Step 2. Download the model](#step-2-download-the-model)
- [Step 3. Prepare the data](#step-3-prepare-the-data)
- [Step 4. Checks (optional)](#step-4-checks-optional)
- [Step 5. Train](#step-5-train)
- [Step 6. Evaluate](#step-6-evaluate)
- [Results](#results)
- [Use your own data](#use-your-own-data)
- [Limitations](#limitations)
- [Troubleshooting](#troubleshooting)
- [Repository layout](#repository-layout)
- [License](#license)
- [Further optimization](#further-optimization)

## Overview

- **Training**: full-parameter SFT of the Gemma 3 12B text model (full vocabulary, tied embedding trained, vision
  tower not used), BF16 compute with FP32 master weights and FP32 AdamW states, 112 packs x 2,048 tokens per
  optimizer step, global token-mean loss on the response tokens only.
- **Packing with sample isolation**: samples are packed into 2,048-token rows; each sample sees only itself
  (block-diagonal causal mask, positions restarting at 0, 1,024-token sliding window on the local layers), so a
  packed sample trains exactly like the sample alone.
- **Parallelism**: 64 ranks = 16 FSDP2 shards x 4 tensor-parallel ranks, plus sequence parallelism and a
  vocabulary-parallel embedding / loss; small `torch.compile` regions for the element-wise work.
- **Attention backward kernel**: a custom NKI kernel computes the attention backward only on the 128 x 128 tiles
  inside each packed sample (the forward stays PyTorch SDPA). Details: [docs/configuration.md](docs/configuration.md).
- **Speed** on the default data (measured, see [Results](#results)): 5.64 s per step,
  16,480 supervised tokens/s, 5.8x faster than the same training without the tuning options; one epoch of
  400,000 samples takes 15 minutes.
- **Checks**: CPU tests against an unsharded float64 reference, device checks of the sample isolation and of the
  attention backward kernel against an FP64 reference, and a token-by-token comparison with LLaMA-Factory's
  preprocessing ([docs/correctness.md](docs/correctness.md)).

## Prerequisites

**Instance**: one trn2.48xlarge (16 Trainium2 chips, 64 logical NeuronCores at LNC=2, 24 GiB HBM per logical core,
2 TiB host memory), from an [EC2 Capacity Block for ML](https://aws.amazon.com/ec2/capacityblocks/) or on-demand
capacity. Inbound SSH only in the security group.

**AMI**: the Neuron DLAMI `Deep Learning AMI Neuron torch-neuronx 2.14.3.1 (Ubuntu 24.04) SDK 2.34.0`. Find its ID
in your Region:

```bash
aws ec2 describe-images --region <region> --owners amazon \
  --filters "Name=name,Values=Deep Learning AMI Neuron torch-neuronx 2.14.3.1 (Ubuntu 24.04) SDK 2.34.0*" \
  --query 'sort_by(Images, &CreationDate)[-1].[ImageId, Name]' --output text
```

Validated versions (other versions are not tested; BF16 numbers can change slightly):

| Component | Version |
|---|---|
| Neuron SDK | 2.34.0 (driver 2.32.6.0, runtime 2.36.8.0, neuronx-cc 2.29.16866) |
| PyTorch / torch-neuronx | 2.14.0 / 2.14.3.1 (the DLAMI venv `/opt/aws_neuronx_venv_torch_neuronx_2_14_3_1`) |
| transformers / accelerate | 5.27.1 / 1.16.0 (added by `scripts/install_deps.sh`) |
| Model | `google/gemma-3-12b-pt` at revision `295efb63d01a7017928f273a94ebb86105c9526f` |

**Model access**: Gemma is gated. Accept the license on the [model page](https://huggingface.co/google/gemma-3-12b-pt)
and create a read token.

**Disk**: put everything on the four instance-store NVMe drives in RAID 0 (about 6.9 TiB; check the device names
with `lsblk`). About 50 GB is used: model 23 GB, text checkpoint 22 GB, data 2-3 GB, compile caches and logs under
1 GB, plus 22 GB per exported fine-tuned model.

```bash
sudo mdadm --create /dev/md0 --level=0 --raid-devices=4 /dev/nvme1n1 /dev/nvme2n1 /dev/nvme3n1 /dev/nvme4n1
sudo mkfs.xfs /dev/md0
sudo mkdir -p /mnt/nvme && sudo mount -o noatime /dev/md0 /mnt/nvme && sudo chown "$USER:$USER" /mnt/nvme
```

> Instance-store data is lost when the instance stops. After a reboot: `sudo mdadm --assemble --scan && sudo mount
> -o noatime /dev/md0 /mnt/nvme`.

All scripts put their files under `GEMMA_ROOT` (default `/mnt/nvme/gemma3-sft`); export it before `source env.sh`
to use another directory. Paths and defaults: [env.sh](env.sh).

## Step 1. Set up the software

```bash
cd /mnt/nvme
git clone https://github.com/terrificdm/gemma3-12b-sft-trainium.git
cd gemma3-12b-sft-trainium
source env.sh                     # activates the DLAMI Neuron venv, LNC=2, caches under GEMMA_ROOT
bash scripts/install_deps.sh      # transformers 5.27.1, accelerate 1.16.0, sacrebleu, pytest; torch / Neuron pinned
bash scripts/check_host.sh        # read-only; ends with HOST CHECK PASS
```

Open a new shell? Run `source env.sh` again. Only one job may use the Neuron devices at a time: the scripts hold
the lock `$NEURON_LOCK`; prefix your own torch commands with `flock "$NEURON_LOCK"`.

## Step 2. Download the model

```bash
read -rs HF_TOKEN && export HF_TOKEN      # paste the token; it is not echoed
bash scripts/download_model.sh            # 24 GB; ends with "RESULT PASS" (every file checked against the Hub)
unset HF_TOKEN
flock "$NEURON_LOCK" python scripts/extract_text_checkpoint.py     # text-only Gemma3ForCausalLM, about 2 minutes
```

`extract_text_checkpoint.py` keeps the `language_model` tensors of the multimodal checkpoint (626 tensors) and writes
`$MODELS_DIR/gemma-3-12b-text`; the vision tower and projector are dropped.

## Step 3. Prepare the data

```bash
python scripts/prepare_data.py all --model_dir $MODELS_DIR/gemma-3-12b-pt --out $DATA_DIR      # about 5 minutes
```

1. **build**: downloads the OPUS archive of the UN Parallel Corpus English-Chinese (1.5 GB, 17.45 M aligned lines),
   draws a seeded random sample of lines, cleans each pair (Chinese lines stored as GBK bytes read as UTF-16 are
   repaired, HTML entities unescaped, mis-aligned or empty lines dropped, exact duplicates dropped), and alternates the
   direction: 200,000 English→Chinese and 200,000 Chinese→English samples (`samples.jsonl`, ShareGPT format), plus a
   disjoint held-out set of 500 + 500 pairs (`heldout.jsonl`).
2. **tokenize**: Gemma 3 tokenizer and chat template; the prompt is
   `Translate the following English text into Chinese.\n\n<text>` (or Chinese into English); only the translation,
   `<end_of_turn>` and the newline after it are supervised.
3. **pack**: longest-that-fits greedy packing into rows of 2,048 tokens (`packed/`: `input_ids`, `labels`,
   `position_ids`, `segment_ids` arrays, `packs.jsonl`, `meta.json`, `SHA256SUMS`).

Default data: 16,774 packs (fill 0.9969), 34,245,335 non-padding and 13,924,327 supervised tokens;
one epoch is 150 steps. `--pairs_per_direction`, `--seed` and `--heldout_per_direction` change the
sample. Each step can also be run alone (`build`, `tokenize`, `pack`).

**Optional, LLaMA-Factory**: to tokenize with LLaMA-Factory 0.9.4 itself (for example to match a GPU pipeline that
uses it) and check that the tokens are identical:

```bash
bash scripts/llamafactory/setup_venv.sh                    # separate CPU-only venv in $LF_VENV
$LF_VENV/bin/python scripts/llamafactory/tokenize_lf.py --model_dir $MODELS_DIR/gemma-3-12b-pt \
  --samples $DATA_DIR/samples.jsonl --out $DATA_DIR/tokens_lf --work_dir $DATA_DIR/lf_work
python scripts/prepare_data.py compare $DATA_DIR/tokens $DATA_DIR/tokens_lf      # RESULT IDENTICAL
```

## Step 4. Checks (optional)

```bash
bash trainer/tests/run_cpu_tests.sh     # 139 CPU tests, about 16 minutes
bash scripts/isolation_check.sh         # sample isolation on the device, about 1 minute; ISOLATION CHECK PASS
bash scripts/kernel_check.sh            # attention backward kernel vs FP64, about 1 minute; KERNEL CHECK PASS
```

What they check: [docs/correctness.md](docs/correctness.md).

## Step 5. Train

```bash
bash scripts/train.sh --name run1 --export      # one epoch with the tuned configuration, then a HF export
tail -f $LOGS_DIR/run1.log | grep --line-buffered '] step '     # one line per step
```

| Option | Default | Meaning |
|---|---|---|
| `--config final \| baseline` | `final` | tuned configuration, or the same training without the tuning options; `-- --attn_bwd sdpa` runs `final` with the SDPA attention backward instead of the custom kernel |
| `--steps N` | `-1` | optimizer steps; `-1` = one epoch (the last, partial step is filled with empty rows that carry no loss) |
| `--export` | off | write the trained weights as a HF `Gemma3ForCausalLM` checkpoint to `$RUNS_DIR/<name>/hf` |
| `--name`, `--data`, `--model`, `--cache` | | run name, packed data, text checkpoint, compile cache directory |
| `-- <flags>` | | extra `trainer.train` flags, e.g. `-- --lr 2e-5 --save_steps 100 --ckpt_dir $RUNS_DIR/run1/ckpt` |

Log line per step (the loss of that step alone, not an interval mean):

```
[08:31:06] step 105/105 loss 0.704170 (token mean 0.704170) grad_norm 0.893809 clip 1.0000 5.6s wall 5.62s peak/core 15.67 GiB
```

Outputs in `$RUNS_DIR/<name>`: `metrics.jsonl` (every step: loss, gradient norm, token counts, times),
`summary.json`, `report.md` (throughput, step times, device memory), `launch_info.txt`, and `hf/` with `--export`.
The first run of a configuration compiles its graphs (about 84 seconds inside the first step); later runs reuse the
compile cache.

## Step 6. Evaluate

```bash
E=$RUNS_DIR/eval
flock "$NEURON_LOCK" python scripts/eval_translation.py run --name finetuned --model $RUNS_DIR/run1/hf --data $DATA_DIR --out $E
flock "$NEURON_LOCK" python scripts/eval_translation.py run --name base --model $MODELS_DIR/gemma-3-12b-text --data $DATA_DIR --out $E
python scripts/eval_translation.py report --out $E     # table in $E/report.md, translations in $E/<name>.json
```

The evaluation runs on the CPU (BF16, greedy decoding, 32 threads) with the training prompt; with the defaults it
takes about 11 minutes for the fine-tuned model and 18 minutes for the base model:

- **held-out**: pairs of the training corpus that are not in the training samples (`heldout.jsonl`): teacher-forced
  loss and translations;
- **WMT22** general-task test sets English→Chinese and Chinese→English, downloaded by
  [sacrebleu](https://github.com/mjpost/sacrebleu) (`--testset` takes any sacrebleu test set, `none` to skip);
- BLEU and chrF with sacrebleu; `--n` sentences per set and direction (default 100).

Other public test sets: [FLORES+](https://huggingface.co/datasets/openlanguagedata/flores_plus) (devtest,
`cmn_Hans` and `eng_Latn`; gated on Hugging Face) and the [WMT test sets](https://www2.statmt.org/) of other years.

## Results

Measured with this repository on one trn2.48xlarge and the default data. Details, per-run reports and the
per-step log: [results/](results/README.md).

**Training speed** (steady state from step 6; wall-clock time, everything included):

| | `--config final` (tuned) | `--config baseline` |
|---|---:|---:|
| Step time, median (s) | 5.64 | 32.86 |
| Supervised tokens/s | 16,480 | 2,835 |
| Non-padding tokens/s | 40,532 | 7,000 |
| Device memory peak per logical core (GiB, of 24) | 20.6 | 18.5 |
| One epoch (150 steps, 400,000 samples) | 14.2 min | about 82 min (from 20 steps) |

Over the same steps 6-20 the tuned configuration is 5.8x faster. Compilation adds about 84 s to the first step of
the first run of a configuration (99 s with an empty cache against 15 s with the cache). Two runs with the same data
gave bitwise identical loss and gradient norm at every step, and so did a fresh clone that prepared its data and
extracted the text checkpoint again.

**Translation quality** after one epoch (`scripts/eval_translation.py`, greedy decoding, 100 sentences per test set
and direction; held-out loss over 200 + 200 held-out pairs):

| Model | Held-out loss | Held-out en→zh | Held-out zh→en | WMT22 en→zh | WMT22 zh→en |
|---|---:|---:|---:|---:|---:|
| Base (`gemma-3-12b-pt` text model) | 1.479 | 1.0 / 2.3 | 9.4 / 23.3 | 1.1 / 3.0 | 3.2 / 14.7 |
| Fine-tuned, one epoch | 0.721 | 53.9 / 49.9 | 48.0 / 70.4 | 42.9 / 37.7 | 21.6 / 48.3 |

BLEU / chrF (sacrebleu). The base model is a pre-trained model: with this prompt it mostly repeats the prompt and runs
to the token cap (it stopped at `<end_of_turn>` in 26 of 400 cases); the fine-tuned model stopped in all 400. The
training data is UN documents only, so the general-domain WMT22 sets score lower than the held-out UN sentences.
Example translations: [results/eval/samples.md](results/eval/samples.md).

## Use your own data

Write `samples.jsonl` in the same ShareGPT format (one JSON object per line with `"id"` and `"conversations"`:
a `human` turn with the prompt and a `gpt` turn with the response), then run `prepare_data.py tokenize` and `pack`
on that directory. Anything that fits the 2,048-token rows works; longer samples are truncated with LLaMA-Factory's
rule. For other pack lengths or batch sizes the memory headroom has to be checked again (the tuned configuration uses
about 20.6 GiB of the 24 GiB per logical core).

## Limitations

- Validated only on the versions above and on trn2.48xlarge (one instance).
- The batch shape is 112 packs x 2,048 tokens (16 DP groups x 7 packs). Other global batches must be a multiple of
  16 x micro-batch; other shapes compile new graphs and were not measured.
- FP32 training with the full 262k vocabulary on 64 ranks hung at the first step in our tests; BF16 (the default)
  is fine. The isolation check uses a compact vocabulary for its FP32 run.
- Evaluation runs on the CPU and is slow for many sentences; it is a sanity check, not a full benchmark.

## Troubleshooting

- **`NEURON_HW_ERR=REPAIRABLE_HBM_UNCORRECTABLE_ERROR`** in a log, or the runtime fails to initialize: reload the
  Neuron driver with no job running (`sudo modprobe -r neuron && sudo modprobe neuron`), or reboot the instance.
- **`Failed to allocate DEVICE memory`** or growing device memory: keep the allocator setting of `scripts/train.sh`
  and the persistent root buffer; with a larger micro-batch, check memory first with a few `--steps`.
- **Another job is using the devices**: every script waits for `$NEURON_LOCK`; `neuron-top` shows what runs.
- **First step takes minutes**: the first run of a configuration compiles; later runs use `$CACHE_DIR`.
- **`/mnt/nvme` empty after a reboot**: re-assemble and mount the RAID (after stop/start the data is gone).

## Repository layout

| Path | Content |
|---|---|
| `env.sh` | directories (`GEMMA_ROOT`), Neuron venv, LNC, compile caches, device lock |
| `trainer/` | the trainer: `train.py` (loop, metrics), `model.py` (TP, FSDP2, sequence / vocabulary parallel, chunked loss, weight loading), `fused.py` (compiled element-wise regions), `attention.py` (query-split SDPA), `varlen_attn.py` (NKI attention backward kernel), `data.py` (export / packed data, masks, loss weights), `dist_utils.py`, `checkpoint.py` (resume, HF export), `isolation_check.py`, `verify_export.py`, `run_neuron.sh`, `tests/` |
| `scripts/` | `check_host.sh`, `install_deps.sh`, `download_model.sh`, `verify_model.py`, `extract_text_checkpoint.py`, `prepare_data.py`, `llamafactory/`, `train.sh`, `run_report.py` (with `monitor_memory.py`), `isolation_check.sh` (with `make_small_model.py`, `export_samples.py`), `kernel_check.sh` (with `kernel_check.py`), `eval_translation.py` |
| `docs/` | `configuration.md` (every option), `correctness.md` (what is trained and how it is checked) |
| `results/` | measured results of this repository |

## License

Apache-2.0, see [LICENSE](LICENSE). Third-party notices: [NOTICE](NOTICE). The Gemma weights are not included and
are subject to the [Gemma Terms of Use](https://ai.google.dev/gemma/terms). The UN Parallel Corpus is provided by the
United Nations without warranty; cite Ziemski, Junczys-Dowmunt and Pouliquen,
[The United Nations Parallel Corpus v1.0](https://aclanthology.org/L16-1561/), LREC 2016.

## Further optimization

Done in this version (part of `--config final`, see [docs/configuration.md](docs/configuration.md)):

| Direction | What was done |
|---|---|
| Small items | the attention output of the forward is kept for the activation-checkpoint recompute, the element-wise parts of the loss are compiled, the masks are built on the device; also lm_head and loss only on the chunks with supervised positions, no device wait after the backward, frozen garbage collection, no recompute in the last 2 layers |
| Attention kernel | an NKI attention backward kernel with FP32 accumulation that visits only the tiles inside packed samples; the forward is still SDPA |

There is more headroom. The gains of the directions below are not measured for this configuration:

| Direction | Effort | Notes |
|---|---|---|
| Attention forward kernel: skip the masked tiles in the forward as well (SDPA still computes the dense causal attention of every row) | 3-5 days | kernel work; its numerics must stay close to the SDPA forward; re-run the isolation and kernel checks |
| Collective/compute overlap: TP collectives overlapped with matmuls, FSDP prefetch and bucket sizes | 2-4 days | reduction order changes; re-check parity |
| Whole-layer compilation: matmuls, projections and collectives in one compiled graph | 4-7 days | higher risk: compile time, memory, FSDP2/DTensor support |
| FP8 matmuls | 3-5 days | **changes the numerical precision**: validate convergence and quality separately |

A newer Neuron SDK may also help; re-run the checks after upgrading.
