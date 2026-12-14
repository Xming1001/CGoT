# CGoT

CGoT 用 Qwen3 生成时序查询程序，经过 DSL 解析、E5 实体与关系链接、图约束求解和确定性执行得到答案。模型可以重编译、查看事实与词表、修改图或选择已检索到的候选。只有 CRON 提供独立的图核验工具。推理只接收问题和图谱信息，金标在轨迹结束后用于评分。

两条训练路线各自从同一基座出发。MultiTQ 和 CRON 分别训练 LoRA，合并各自的最佳 SFT 权重后做全参数 GRPO。ICEWS 使用 **CRON 的 GRPO 权重**做跨数据集测试。

## 环境和模型

从仓库根目录运行。建议在集群上新建 Python 3.11 环境并提前安装依赖。以下示例使用 [PyTorch 2.7.1 的 CUDA 12.8 构建](https://pytorch.org/get-started/previous-versions/)，需配合支持 B200 的驱动。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

在联网节点下载 [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) 和 [E5-base-v2](https://huggingface.co/intfloat/e5-base-v2)。已备好模型时可直接设置 `QWEN_MODEL`、`E5_MODEL` 指向两个本地目录。计算节点全程离线运行。

```bash
hf download Qwen/Qwen3-4B-Instruct-2507 --local-dir models/Qwen3-4B-Instruct-2507 \
  --include '*.json' '*.safetensors' '*.txt' '*.jinja'
hf download intfloat/e5-base-v2 --local-dir models/e5-base-v2 \
  --include 'config.json' 'tokenizer*.json' 'special_tokens_map.json' 'vocab.txt' 'model.safetensors'
```

## 数据

`data/` 已包含三张图和 630,442 条官方问答，其中 77,549 条用于全量测试。8 个 gzip 文件合计 48.20 MiB。克隆后直接读取，无需手动下载或解压。若要读取另一份同结构数据，可设置 `DATA_ROOT` 目录，支持原文件名或额外带 `.gz` 的文件名。

| 数据集 | 训练 | 验证 | 测试 | 测试权重 |
| --- | ---: | ---: | ---: | --- |
| [MultiTQ](https://github.com/czy1999/MultiTQ/tree/main/data) | 386,787 | 57,979 | 54,584 | MultiTQ GRPO |
| [Timeline CRON](https://github.com/PascalSun/TimelineKGQA/tree/main/Datasets) | 25,032 | 8,344 | 8,344 | CRON GRPO |
| [Timeline ICEWS Actor](https://github.com/PascalSun/TimelineKGQA/tree/main/Datasets) | 57,453 | 17,298 | 14,621 | CRON GRPO |

Timeline 按官方 `*_questions_all.json` 的 `split` 字段计数。ICEWS 只用测试划分。CRON 图谱的 652 条无效日期或逆序区间由求解器跳过。测试保留 CRON 的 198 条和 ICEWS 的 80 条空时长标签，接受显式无答案或零时长，空预测记错。输出同时报告全量和非空标签子集的 Hits@1、Exact Set EM、集合 F1。

### 训练样本

`sft/{multitq,cron}/` 各有一份 `train.jsonl` 和 `validation.jsonl`，均来自官方训练集，按题号分开。**题数**按文件中不同的 `id` 统计，**样本数**按 JSONL 行数统计。每行监督一次决策，训练只对助手生成的 DSL 或动作及其结束符计算损失。一道题可以有多条处理路径，每条路径又可以分成多步。例如，查词表、修图、停止会产生三行监督，共用一个题号。

| 数据集 | SFT 训练题数 | SFT 训练样本 | SFT 内部验证题数 | SFT 验证样本 | GRPO 训练题数 | GRPO 验证题数 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| MultiTQ | 1,441 | 8,843 | 105 | 516 | 4,800 | 600 |
| CRON | 1,413 | 4,403 | 152 | 421 | 4,800 | 600 |

这些 SFT 标签均在本地构造，外部教师 API 调用次数为 0。MultiTQ 用题面规则和词表生成初始 DSL，CRON 用官方训练标注和规则构造初始 DSL，再通过图谱执行核验。修复样本包括在原始 DSL 上模拟的错误，以及本地 Qwen 编译器实际产生的错误。排序样本用求解器检索的候选和训练金标构造停止、翻页或提升候选的动作。

下表按来源题号互斥分组，每格为 **题数 / 监督行数**。原始 DSL 组包含同一题派生的修复、重试和其他动作。

| 数据集与划分 | 原始 DSL 及派生决策 | 新增真实错误修复 | 新增候选排序 | 合计 |
| --- | ---: | ---: | ---: | ---: |
| MultiTQ 训练 | 1,000 / 7,907 | 246 / 738 | 195 / 198 | 1,441 / 8,843 |
| MultiTQ 内部验证 | 50 / 389 | 36 / 108 | 19 / 19 | 105 / 516 |
| CRON 训练 | 544 / 3,261 | 0 / 0 | 869 / 1,142 | 1,413 / 4,403 |
| CRON 内部验证 | 50 / 289 | 0 / 0 | 102 / 132 | 152 / 421 |

### GRPO 抽题

GRPO 根据 `src/data_io.py` 在本地从官方训练集抽题，排除 SFT 题号、重复问法及留出集的题号和问法。CRON 还排除与留出集等价的事件任务以及直接暴露目标实体的训练问题。图谱中的事实可被不同问题共享。验证面板每套 600 题，只用于选择检查点。

- MultiTQ 按六类问题的固定比例混合抽样。默认随机种子下，Single 共 1,875 道，Multiple 共 2,925 道。
- CRON 默认前 50 步每步抽 16 道简单题，第 51 至 200 步每步抽中等、复杂题各 8 道，最后 100 步每步抽简单题 4 道、中等题 6 道、复杂题 6 道。合计简单题 1,200 道、中等题 1,800 道、复杂题 1,800 道。题号和标准化题干均不重复，同一事件任务可以有不同问法。

## 提交作业

七个入口默认各申请一张 GPU。请在仓库根目录激活环境后提交。集群的分区、账户和 GPU 资源名由提交方指定。可通过 `PYTHON` 指定解释器绝对路径，通过 `OUTPUT_ROOT` 指向有充足空间的共享目录，默认写入 `outputs/`。

先运行 CPU 检查。SFT 检查真实分词和监督范围，GRPO 检查课程与图谱，评测检查完整测试划分和图谱。若已训练，可给后两类检查加上对应的作业号或 `--ckpt` 核对模型文件。

```bash
for script in slurm/*.slurm; do
  bash "$script" --check || exit 1
done
```

下面的 Bash 命令会提交两条独立的训练链和三次全量测试。将 `b200` 改成集群实际分区名，需要账户或型号限制时在 `sbatch` 参数中补充。后续作业只在对应前置作业成功后启动。

```bash
set -euo pipefail
export PYTHON="$(command -v python)"
partition=b200
submit_cgot() {
  local reply
  reply=$(sbatch --parsable --partition="$partition" --kill-on-invalid-dep=yes "$@") || return 1
  printf '%s\n' "${reply%%;*}"
}

ms=$(submit_cgot slurm/sft_multitq.slurm)
cs=$(submit_cgot slurm/sft_cron.slurm)
mg=$(submit_cgot --dependency=afterok:"$ms" slurm/grpo_multitq.slurm --sft-job "$ms")
cg=$(submit_cgot --dependency=afterok:"$cs" slurm/grpo_cron.slurm --sft-job "$cs")
printf 'MultiTQ SFT %s GRPO %s\nCRON SFT %s GRPO %s\n' "$ms" "$mg" "$cs" "$cg"
submit_cgot --dependency=afterok:"$mg" slurm/eval_multitq.slurm --grpo-job "$mg"
submit_cgot --dependency=afterok:"$cg" slurm/eval_cron.slurm --grpo-job "$cg"
submit_cgot --dependency=afterok:"$cg" slurm/eval_icews.slurm --grpo-job "$cg"
```

首次使用 B200 时可先独立跑 SFT，再对已有 SFT 作业做 10 步试跑。用实际编号替换下方示例编号。短跑用于检查显存和更新信号，正式作业重新从 SFT 开始。

```bash
sbatch --partition=b200 slurm/grpo_cron.slurm --sft-job 12345 --steps 10 --save-every 10
```

### CRON 核验工具消融

用同一个已完成的 CRON GRPO 作业做两次全量评测。将 `12345` 替换为实际作业号。两次运行各有独立输出目录。

```bash
sbatch --partition=b200 slurm/eval_cron.slurm --grpo-job 12345
sbatch --partition=b200 slurm/eval_cron.slurm --grpo-job 12345 --no-verifier
```

`--no-verifier` 只影响推理。它跳过 `CronRefiner` 的构造，从提示和合法动作中移除 `verify_graph()`，保持其他动作的字母不变。`metrics.json` 记录 `verifier_enabled`、`verifier_calls` 和 `model_dtype`。关闭时调用数应为 0。比较两次运行的 Hits@1、EM 和 F1 可以衡量推理阶段开放该工具的影响，模型训练时见过的核验示范仍然保留。

单独以空候选列表调用 `CronRefiner.refine(question, [])`，在 8,344 道 CRON 测试题中有 4,334 道返回证据（51.9%）。这衡量的是工具覆盖率。模型是否调用工具、答案是否命中要分别统计。

CRON 训练集的 681 条 `promote()` 监督中，196 条（28.8%）所在页面至少有两个候选，且可见候选的 `dates`、`support` 均相同。其中 140 条有多个可选的 `promote` 动作，41 条的目标是第一个可选位置。要检验位置偏置，可固定题目、图和证据，打乱候选顺序并同步重映射动作，再按候选内容比较选择。当前数据保留原顺序。

## 参数和产物

| 阶段 | 默认配置 | 选择依据 |
| --- | --- | --- |
| SFT | LoRA r=32、α=64、dropout 0.05，学习率 1e-4，有效批量 32，每卡 4 条累积 8 次，3 轮 | 每轮验证，取最低验证损失 |
| GRPO | 每步 16 题 × 12 条轨迹，300 个采样步，温度 1.0，峰值学习率 5e-7，KL 0.02，clip 0.2，1 次更新遍历 | 第 0 步评估 SFT，随后每 100 步及最后一步验证，按 GRPO 的 Hits@1 选优，平分看 EM |
| 全量测试 | 贪心生成，DSL 最多 256 个新 token，最多 4 次追加操作 | 一次覆盖完整测试划分 |

每套 GRPO 默认使用 4,800 道不同训练题，共 57,600 条轨迹。两套训练共用 [同一奖励函数](src/metrics.py)。

> R = H − 0.05 × max(0, T − B)

- **H** 在所有节点都有证据、图中事件与输出相连、返回类型合法且首项命中时为 1，其余为 0。求解时遵循时间关系的方向，检查连通性时从输出节点沿约束的两端遍历。等价的 `E1 BEFORE E2` 和 `E2 AFTER E1` 获得相同的连通性判定。集合 EM 和 F1 单独报告。
- **T** 计首次编译和后续主动操作。重编译指令及新程序合计一步，停止、自动链接和求解免费。
- **B** 由数据集标注预先确定。MultiTQ 的 Single、Multiple 分别给 1、2 步，CRON 的 simple、medium、complex 分别给 1、2、3 步。这些是难度预算，与生成的事件数量无关。

例如，两套数据中预算为 2 步的题做了 4 步，答对得 0.90，答错得 −0.10。每题的 12 条轨迹在组内计算优势。全错组或奖励无差异的组都不参与更新，所以采样步数可能多于实际更新次数。

GRPO 全参更新 Qwen，采用 BF16 混合精度计算，主参数、梯度和 AdamW 状态均为 FP32。冻结的独立 SFT 参考模型和全量评测模型使用 BF16 权重，各约 7.49 GiB。GRPO 单卡的 Qwen 主参数、梯度、两份 AdamW 状态和参考权重合计约 67.43 GiB，实际峰值还包括 E5、激活值、缓存等。E5 保留固定词表向量和已排序的候选名称，查询向量只在当前批次使用。

每次生成微批量默认 32，梯度微批量默认 4。显存紧张时可先调低 `--generation-batch` 和 `--micro-batch`，保持每步采样数。单节点多卡 GRPO 需在提交时申请相应 GPU 数，并设 `NGPU` 为 16 的约数，每题的 12 条轨迹始终在同一张卡上。

- `outputs/sft/<数据集>/<作业号>/adapter/` 保存最佳 LoRA。
- `outputs/grpo/<数据集>/<作业号>/` 保存 `preflight.json`、`training.jsonl`、验证记录及完整的 Hugging Face 模型。每个 FP32 检查点约 15 GiB。查看 `best.json` 的 `beats_sft` 判断是否超过原 SFT。
- `outputs/eval/<数据集>/<作业号>/` 保存逐题 `predictions.jsonl` 和 `metrics.json`。需要复测时可用 `--ckpt 路径` 指向检查点、适配器或含 `best.json` 的作业目录。

数据来源为 Chen 等的 [MultiTQ](https://github.com/czy1999/MultiTQ) 和 Pascal Sun 等的 [TimelineKGQA](https://github.com/PascalSun/TimelineKGQA)。保留了 [TimelineKGQA 的许可声明](data/TimelineKGQA/LICENSE)。当前副本用于私有项目协作。MultiTQ 上游未明确标注单独的数据再分发许可，公开或再次分发前请核实授权。
