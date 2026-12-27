# 在 AWS Trainium2 上对 Gemma 3 12B 做全参数 SFT

[English](README.md)

本仓库在一台 AWS **trn2.48xlarge**（16 颗 Trainium2 芯片）上，对
[google/gemma-3-12b-pt](https://huggingface.co/google/gemma-3-12b-pt) 的文本部分（全部 11.77 B 参数）做全参数监督微调，
使用 Neuron 上的原生 PyTorch（torch-neuronx）、FSDP2 和张量并行。示例任务是基于公开语料
[联合国平行语料库](https://opus.nlpl.eu/UNPC/corpus/version/UNPC)的英中互译；同样格式的任何指令数据都可以用。

流程：启动实例 → 安装软件 → 下载模型 → 准备数据 →（可选）运行检查 → 训练 → 评估。

## 目录

- [概览](#概览)
- [前提条件](#前提条件)
- [第 1 步：安装软件](#第-1-步安装软件)
- [第 2 步：下载模型](#第-2-步下载模型)
- [第 3 步：准备数据](#第-3-步准备数据)
- [第 4 步：检查（可选）](#第-4-步检查可选)
- [第 5 步：训练](#第-5-步训练)
- [第 6 步：评估](#第-6-步评估)
- [结果](#结果)
- [使用自己的数据](#使用自己的数据)
- [限制](#限制)
- [常见问题](#常见问题)
- [仓库结构](#仓库结构)
- [许可证](#许可证)
- [进一步优化](#进一步优化)

## 概览

- **训练**：Gemma 3 12B 文本模型全参数 SFT（完整词表，绑定的 embedding 参与训练，不使用视觉塔），BF16 计算，FP32 主权重和
  FP32 AdamW 状态，每个优化器步 112 个 pack x 2,048 token，只在回复 token 上计算全局 token 平均损失。
- **带样本隔离的 packing**：样本被打包进 2,048 token 的行；每个样本只看到自己（块对角因果掩码、位置从 0 重新开始、局部层
  1,024 token 滑动窗口），所以打包后的样本和单独训练该样本的结果一样。
- **并行**：64 个 rank = 16 个 FSDP2 分片 x 4 个张量并行 rank，加上序列并行和按词表切分的 embedding / 损失；逐元素计算用
  小块 `torch.compile`。
- **注意力反向 kernel**：自写的 NKI kernel 只在每个打包样本内部的 128 x 128 块上计算注意力反向（前向仍是 PyTorch SDPA）。
  详见 [docs/configuration.md](docs/configuration.md)。
- **速度**（默认数据实测，见[结果](#结果)）：每步 5.64 秒，每秒 16,480 个监督 token，比不加调优选项的同一训练快 5.8 倍；
  40 万条样本的一个 epoch 用时 15 分钟。
- **检查**：与未切分的 float64 参考实现对比的 CPU 测试，设备上的样本隔离检查和注意力反向 kernel 与 FP64 参考的对比，以及
  与 LLaMA-Factory 预处理逐 token 对比（[docs/correctness.md](docs/correctness.md)）。

## 前提条件

**实例**：一台 trn2.48xlarge（16 颗 Trainium2 芯片，LNC=2 时 64 个逻辑 NeuronCore，每个逻辑核 24 GiB HBM，2 TiB 主机内存），
来自 [EC2 Capacity Block for ML](https://aws.amazon.com/ec2/capacityblocks/) 或按需容量。安全组只开放入站 SSH。

**AMI**：Neuron DLAMI `Deep Learning AMI Neuron torch-neuronx 2.14.3.1 (Ubuntu 24.04) SDK 2.34.0`。在你的 Region 中查 ID：

```bash
aws ec2 describe-images --region <region> --owners amazon \
  --filters "Name=name,Values=Deep Learning AMI Neuron torch-neuronx 2.14.3.1 (Ubuntu 24.04) SDK 2.34.0*" \
  --query 'sort_by(Images, &CreationDate)[-1].[ImageId, Name]' --output text
```

验证过的版本（其他版本未测试；BF16 数值可能略有不同）：

| 组件 | 版本 |
|---|---|
| Neuron SDK | 2.34.0（驱动 2.32.6.0，运行时 2.36.8.0，neuronx-cc 2.29.16866） |
| PyTorch / torch-neuronx | 2.14.0 / 2.14.3.1（DLAMI 自带 venv `/opt/aws_neuronx_venv_torch_neuronx_2_14_3_1`） |
| transformers / accelerate | 5.27.1 / 1.16.0（由 `scripts/install_deps.sh` 安装） |
| 模型 | `google/gemma-3-12b-pt`，revision `295efb63d01a7017928f273a94ebb86105c9526f` |

**模型访问**：Gemma 需要授权。在[模型页面](https://huggingface.co/google/gemma-3-12b-pt)接受许可，并创建一个 read token。

**磁盘**：所有文件放在四块实例存储 NVMe 组成的 RAID 0 上（约 6.9 TiB；用 `lsblk` 确认设备名）。约占用 50 GB：模型 23 GB、
文本检查点 22 GB、数据 2-3 GB、编译缓存和日志不到 1 GB，每导出一个微调模型再加 22 GB。

```bash
sudo mdadm --create /dev/md0 --level=0 --raid-devices=4 /dev/nvme1n1 /dev/nvme2n1 /dev/nvme3n1 /dev/nvme4n1
sudo mkfs.xfs /dev/md0
sudo mkdir -p /mnt/nvme && sudo mount -o noatime /dev/md0 /mnt/nvme && sudo chown "$USER:$USER" /mnt/nvme
```

> 实例停止后实例存储的数据会丢失。重启后执行：`sudo mdadm --assemble --scan && sudo mount -o noatime /dev/md0 /mnt/nvme`。

所有脚本都把文件放在 `GEMMA_ROOT` 下（默认 `/mnt/nvme/gemma3-sft`）；要换目录，在 `source env.sh` 之前 export 它。
路径和默认值见 [env.sh](env.sh)。

## 第 1 步：安装软件

```bash
cd /mnt/nvme
git clone https://github.com/terrificdm/gemma3-12b-sft-trainium.git
cd gemma3-12b-sft-trainium
source env.sh                     # 激活 DLAMI 的 Neuron venv，LNC=2，缓存放在 GEMMA_ROOT 下
bash scripts/install_deps.sh      # transformers 5.27.1、accelerate 1.16.0、sacrebleu、pytest；torch / Neuron 版本不动
bash scripts/check_host.sh        # 只读检查；最后一行是 HOST CHECK PASS
```

新开 shell 后要重新 `source env.sh`。同一时间只能有一个任务使用 Neuron 设备：脚本会持有锁 `$NEURON_LOCK`；你自己的 torch
命令前面加 `flock "$NEURON_LOCK"`。

## 第 2 步：下载模型

```bash
read -rs HF_TOKEN && export HF_TOKEN      # 粘贴 token，不会回显
bash scripts/download_model.sh            # 24 GB；最后输出 "RESULT PASS"（每个文件都与 Hub 校验过）
unset HF_TOKEN
flock "$NEURON_LOCK" python scripts/extract_text_checkpoint.py     # 生成纯文本 Gemma3ForCausalLM，约 2 分钟
```

`extract_text_checkpoint.py` 保留多模态检查点里的 `language_model` 张量（626 个），写到 `$MODELS_DIR/gemma-3-12b-text`；
视觉塔和投影层被丢弃。

## 第 3 步：准备数据

```bash
python scripts/prepare_data.py all --model_dir $MODELS_DIR/gemma-3-12b-pt --out $DATA_DIR      # 约 5 分钟
```

1. **build**：下载 OPUS 上的联合国平行语料库英中版本（1.5 GB，17.45 M 对齐行），按固定种子随机抽样，逐对清洗（修复按
   UTF-16 读入的 GBK 字节导致的中文乱码、反转义 HTML 实体、丢弃错位或空行、丢弃完全重复的行），并交替翻译方向：
   200,000 条英→中和 200,000 条中→英样本（`samples.jsonl`，ShareGPT 格式），另有不相交的 500 + 500 对留出集（`heldout.jsonl`）。
2. **tokenize**：Gemma 3 tokenizer 和对话模板；提示词是 `Translate the following English text into Chinese.\n\n<text>`
   （或 Chinese into English）；只有译文、`<end_of_turn>` 和其后的换行参与监督。
3. **pack**：按"能放下的最长样本优先"的贪心策略打包成 2,048 token 的行（`packed/`：`input_ids`、`labels`、`position_ids`、
   `segment_ids` 数组，以及 `packs.jsonl`、`meta.json`、`SHA256SUMS`）。

默认数据：16,774 个 pack（填充率 0.9969），34,245,335 个非填充 token，13,924,327 个监督 token；一个 epoch 是
150 步。`--pairs_per_direction`、`--seed` 和 `--heldout_per_direction` 可以改变抽样。每个子步骤也可以单独运行
（`build`、`tokenize`、`pack`）。

**可选：LLaMA-Factory**。如果想用 LLaMA-Factory 0.9.4 本身做 tokenize（比如要与使用它的 GPU 流程对齐），并检查 token 完全一致：

```bash
bash scripts/llamafactory/setup_venv.sh                    # 在 $LF_VENV 建一个独立的纯 CPU venv
$LF_VENV/bin/python scripts/llamafactory/tokenize_lf.py --model_dir $MODELS_DIR/gemma-3-12b-pt \
  --samples $DATA_DIR/samples.jsonl --out $DATA_DIR/tokens_lf --work_dir $DATA_DIR/lf_work
python scripts/prepare_data.py compare $DATA_DIR/tokens $DATA_DIR/tokens_lf      # RESULT IDENTICAL
```

## 第 4 步：检查（可选）

```bash
bash trainer/tests/run_cpu_tests.sh     # 139 个 CPU 测试，约 16 分钟
bash scripts/isolation_check.sh         # 设备上的样本隔离检查，约 1 分钟；ISOLATION CHECK PASS
bash scripts/kernel_check.sh            # 注意力反向 kernel 与 FP64 对比，约 1 分钟；KERNEL CHECK PASS
```

检查内容见 [docs/correctness.md](docs/correctness.md)。

## 第 5 步：训练

```bash
bash scripts/train.sh --name run1 --export      # 用调优配置训练一个 epoch，然后导出 HF 格式
tail -f $LOGS_DIR/run1.log | grep --line-buffered '] step '     # 每步一行
```

| 选项 | 默认值 | 含义 |
|---|---|---|
| `--config final \| baseline` | `final` | 调优配置，或不加调优选项的同一训练；`-- --attn_bwd sdpa` 表示 `final` 配置改用 SDPA 的注意力反向，不用自写 kernel |
| `--steps N` | `-1` | 优化器步数；`-1` = 一个 epoch（最后不满的一步用不带损失的空行补齐） |
| `--export` | 关 | 把训练后的权重以 HF `Gemma3ForCausalLM` 格式写到 `$RUNS_DIR/<name>/hf` |
| `--name`、`--data`、`--model`、`--cache` | | 运行名、打包数据、文本检查点、编译缓存目录 |
| `-- <flags>` | | 额外的 `trainer.train` 参数，例如 `-- --lr 2e-5 --save_steps 100 --ckpt_dir $RUNS_DIR/run1/ckpt` |

每步一行日志（是该步自己的损失，不是区间平均）：

```
[08:31:06] step 105/105 loss 0.704170 (token mean 0.704170) grad_norm 0.893809 clip 1.0000 5.6s wall 5.62s peak/core 15.67 GiB
```

`$RUNS_DIR/<name>` 下的输出：`metrics.jsonl`（每步的损失、梯度范数、token 数、耗时）、`summary.json`、`report.md`（吞吐、
步时间、设备内存）、`launch_info.txt`，加 `--export` 时还有 `hf/`。某个配置第一次运行时会编译计算图（在第一步里，约 84 秒）；
之后的运行复用编译缓存。

## 第 6 步：评估

```bash
E=$RUNS_DIR/eval
flock "$NEURON_LOCK" python scripts/eval_translation.py run --name finetuned --model $RUNS_DIR/run1/hf --data $DATA_DIR --out $E
flock "$NEURON_LOCK" python scripts/eval_translation.py run --name base --model $MODELS_DIR/gemma-3-12b-text --data $DATA_DIR --out $E
python scripts/eval_translation.py report --out $E     # 表格在 $E/report.md，译文在 $E/<name>.json
```

评估在 CPU 上运行（BF16，贪心解码，32 线程），使用与训练相同的提示词；默认参数下微调后模型约 11 分钟，基座模型约 18 分钟：

- **留出集**：训练语料中未进入训练样本的句对（`heldout.jsonl`）：teacher-forcing 损失和译文；
- **WMT22** 通用任务英→中和中→英测试集，由 [sacrebleu](https://github.com/mjpost/sacrebleu) 下载（`--testset` 可填任何
  sacrebleu 测试集，填 `none` 跳过）；
- 用 sacrebleu 计算 BLEU 和 chrF；`--n` 是每个测试集每个方向的句数（默认 100）。

其他公开测试集：[FLORES+](https://huggingface.co/datasets/openlanguagedata/flores_plus)（devtest，`cmn_Hans` 和 `eng_Latn`；
在 Hugging Face 上需要授权）以及其他年份的 [WMT 测试集](https://www2.statmt.org/)。

## 结果

用本仓库在一台 trn2.48xlarge 上、默认数据实测。详细数据、每次运行的报告和逐步日志见
[results/](results/README.md)。

**训练速度**（从第 6 步开始的稳态；墙钟时间，包含所有开销）：

| | `--config final`（调优） | `--config baseline` |
|---|---:|---:|
| 每步时间中位数（秒） | 5.64 | 32.86 |
| 监督 token/秒 | 16,480 | 2,835 |
| 非填充 token/秒 | 40,532 | 7,000 |
| 每个逻辑核的设备内存峰值（GiB，共 24） | 20.6 | 18.5 |
| 一个 epoch（150 步，40 万条样本） | 14.2 分钟 | 约 82 分钟（按 20 步推算） |

在相同的第 6-20 步上，调优配置快 5.8 倍。某个配置第一次运行时，编译让第一步多出约 84 秒（空缓存 99 秒，有缓存 15 秒）。
同样数据的两次运行，每一步的损失和梯度范数逐位相同；一个全新 clone（重新准备数据、重新提取文本检查点）的结果也逐位相同。

**翻译质量**：训练一个 epoch 后（`scripts/eval_translation.py`，贪心解码，每个测试集每个方向 100 句；留出集损失基于
200 + 200 个留出句对）：

| 模型 | 留出集损失 | 留出集 英→中 | 留出集 中→英 | WMT22 英→中 | WMT22 中→英 |
|---|---:|---:|---:|---:|---:|
| 基座（`gemma-3-12b-pt` 文本模型） | 1.479 | 1.0 / 2.3 | 9.4 / 23.3 | 1.1 / 3.0 | 3.2 / 14.7 |
| 微调一个 epoch 后 | 0.721 | 53.9 / 49.9 | 48.0 / 70.4 | 42.9 / 37.7 | 21.6 / 48.3 |

表中是 BLEU / chrF（sacrebleu）。基座是预训练模型，用这个提示词时基本是在重复提示、一直生成到长度上限（400 句里只有 26 句停在
`<end_of_turn>`）；微调后 400 句全部正常停止。训练数据只有联合国文件，所以通用领域的 WMT22 分数低于留出的联合国句子。
译文示例见 [results/eval/samples.md](results/eval/samples.md)。

## 使用自己的数据

按相同的 ShareGPT 格式写 `samples.jsonl`（每行一个 JSON 对象，包含 `"id"` 和 `"conversations"`：一个带提示词的 `human`
轮和一个带回复的 `gpt` 轮），然后在该目录上运行 `prepare_data.py tokenize` 和 `pack`。能放进 2,048 token 行的数据都可以；
更长的样本按 LLaMA-Factory 的规则截断。如果换 pack 长度或 batch 大小，需要重新确认内存余量（调优配置每个逻辑核约用
24 GiB 中的 20.6 GiB）。

## 限制

- 只在上述版本和 trn2.48xlarge（单实例）上验证过。
- batch 形状是 112 个 pack x 2,048 token（16 个 DP 组 x 7 个 pack）。其他全局 batch 必须是 16 x micro-batch 的倍数；其他形状会
  编译新的计算图，没有测过。
- 在我们的测试中，64 个 rank、完整 262k 词表的 FP32 训练会卡在第一步；BF16（默认）没有问题。隔离检查的 FP32 运行使用精简词表。
- 评估在 CPU 上运行，句子多时很慢；它是一个合理性检查，不是完整的基准评测。

## 常见问题

- 日志里出现 **`NEURON_HW_ERR=REPAIRABLE_HBM_UNCORRECTABLE_ERROR`**，或运行时初始化失败：在没有任务运行时重新加载 Neuron
  驱动（`sudo modprobe -r neuron && sudo modprobe neuron`），或重启实例。
- **`Failed to allocate DEVICE memory`** 或设备内存持续增长：保留 `scripts/train.sh` 里的分配器设置和持久化 root buffer；
  加大 micro-batch 时先用少量 `--steps` 检查内存。
- **设备被其他任务占用**：每个脚本都会等待 `$NEURON_LOCK`；`neuron-top` 可以看到正在运行的任务。
- **第一步要几分钟**：配置第一次运行时要编译；之后的运行使用 `$CACHE_DIR`。
- **重启后 `/mnt/nvme` 是空的**：重新组装并挂载 RAID（stop/start 之后数据已经没有了）。

## 仓库结构

| 路径 | 内容 |
|---|---|
| `env.sh` | 目录（`GEMMA_ROOT`）、Neuron venv、LNC、编译缓存、设备锁 |
| `trainer/` | 训练器：`train.py`（训练循环、指标）、`model.py`（TP、FSDP2、序列 / 词表并行、分块损失、权重加载）、`fused.py`（编译的逐元素区域）、`attention.py`（按 query 切分的 SDPA）、`varlen_attn.py`（NKI 注意力反向 kernel）、`data.py`（导出 / 打包数据、掩码、损失权重）、`dist_utils.py`、`checkpoint.py`（续训、HF 导出）、`isolation_check.py`、`verify_export.py`、`run_neuron.sh`、`tests/` |
| `scripts/` | `check_host.sh`、`install_deps.sh`、`download_model.sh`、`verify_model.py`、`extract_text_checkpoint.py`、`prepare_data.py`、`llamafactory/`、`train.sh`、`run_report.py`（以及 `monitor_memory.py`）、`isolation_check.sh`（以及 `make_small_model.py`、`export_samples.py`）、`kernel_check.sh`（以及 `kernel_check.py`）、`eval_translation.py` |
| `docs/` | `configuration.md`（全部选项）、`correctness.md`（训练的内容和检查方法） |
| `results/` | 本仓库的实测结果 |

## 许可证

Apache-2.0，见 [LICENSE](LICENSE)。第三方声明见 [NOTICE](NOTICE)。仓库不包含 Gemma 权重，权重受
[Gemma 使用条款](https://ai.google.dev/gemma/terms)约束。联合国平行语料库由联合国提供，不附带任何担保；引用：Ziemski、
Junczys-Dowmunt 和 Pouliquen，[The United Nations Parallel Corpus v1.0](https://aclanthology.org/L16-1561/)，LREC 2016。

## 进一步优化

本版已经完成的（都包含在 `--config final` 里，见 [docs/configuration.md](docs/configuration.md)）：

| 方向 | 做了什么 |
|---|---|
| 小项 | 前向的注意力输出留给激活检查点的重计算使用、编译损失中的逐元素部分、在设备上构造掩码；另外：lm_head 和损失只算含监督位置的分块、反向之后不再等待设备、冻结 Python 垃圾回收、最后 2 层不做重计算 |
| 注意力 kernel | 一个 FP32 累加、只访问打包样本内部块的 NKI 注意力反向 kernel；前向仍是 SDPA |

还有优化空间。下面各方向的收益没有在当前配置上实测：

| 方向 | 工作量 | 说明 |
|---|---|---|
| 注意力前向 kernel：前向也跳过被掩码的块（SDPA 仍对每一行计算完整的因果注意力） | 3-5 天 | kernel 开发；数值要与 SDPA 前向保持接近；需重跑隔离检查和 kernel 检查 |
| 通信与计算重叠：TP 通信与矩阵乘重叠、FSDP 预取和 bucket 大小 | 2-4 天 | 归约顺序会变；需重新检查一致性 |
| 整层编译：矩阵乘、投影和通信放进一个编译图 | 4-7 天 | 风险较高：编译时间、内存、FSDP2/DTensor 支持 |
| FP8 矩阵乘 | 3-5 天 | **会改变数值精度**：需单独验证收敛和质量 |

更新的 Neuron SDK 也可能有帮助；升级后要重跑检查。
