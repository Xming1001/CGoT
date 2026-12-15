# BiLayer-R1 · B200 训练与评测

> [!IMPORTANT]
> **直接训练和评测需要完整迁移包 `bilayer_b200.tar.gz`、同名 `.sha256` 校验文件和本地 Qwen3-4B-Instruct-2507 基座。** 请向项目维护者索取本次含 ICEWS 的迁移包。仅克隆 GitHub 仓库无法直接开训。公开仓库提供源码和两份 SFT 对话，完整包另含审计锁、GRPO 题池、三套图谱、评测数据、E5 和所需的 `verl` 代码。基座权重需自行准备。
>
> **运行目录**为解压后的 `bilayer_b200/`。**模型推荐位置**为 `bilayer_b200/models/Qwen3-4B-Instruct-2507/`。**原始问答数据**在 `bilayer_b200/Temp-R1-vllm085/data/`，**实际训练题表**在 `bilayer_b200/bi_layer_agent/runs/stage1/`。

## 合作者快速开始

两条链路分别从同一份原始基座起步，独立保存完整权重。

| 训练链路 | SFT 对话 / 监督动作 | GRPO 默认抽题 / 在线轨迹 | 最终评测 |
|---|---:|---:|---|
| MultiTQ → MultiTQ | 805 / 4,758 | 125,244 / 1,001,952 | 用 MultiTQ 检查点测 MultiTQ |
| CRON → CRON | 951 / 5,368 | 14,628 / 117,024 | 同一个 CRON 检查点测 CRON 域内和 ICEWS 域外 |

CRON 的 951 条含 880 条官方原题和 71 条审核通过的派生拒答。ICEWS 只用于域外测试，不参加 SFT、GRPO 或选模。两套 GRPO 均在线采样，无需调教师 API 或提前生成轨迹。

### 1. 解压、放置模型和安装环境

在存放压缩包及其校验文件的目录执行，使用空的解压位置。以下命令适用于 Bash 和 Python 3.10 或 3.11。训练和评测命令请在已经分配的 B200 作业或容器中执行。

```bash
set -euo pipefail
sha256sum --check bilayer_b200.tar.gz.sha256
tar -xzf bilayer_b200.tar.gz
cd bilayer_b200
```

把完整的 Hugging Face 格式模型目录复制或链接到 `models/Qwen3-4B-Instruct-2507/`，与包内的 `models/e5-base-v2/` 并列。目录内应直接可见 `config.json`、`tokenizer.json`、`tokenizer_config.json`、`model.safetensors.index.json` 和索引列出的所有权重分片。若已有模型，直接把下面的 `BASE` 改成该模型目录的绝对路径，无需复制。不要把模型放到 `data/`。

```bash
BASE="$PWD/models/Qwen3-4B-Instruct-2507"
RUN="$PWD/checkpoints/qwen3-4b-independent"
MT="$RUN/multitq"
CR="$RUN/cron"
mkdir -p "$MT" "$CR"
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r b200/requirements.txt
export PYTHON_BIN="$(command -v python)"
export SFT_SOURCE=auto PROMPT_VARIANT=standard
unset GRPO_STEPS
bash b200/run.sh check "$BASE"
```

使用已有的 B200 环境时可跳过新建虚拟环境和重装 PyTorch。安装命令参见 [PyTorch 官方版本表](https://pytorch.org/get-started/previous-versions/)。`check` 核对文件哈希、来源与交集、SFT 分组、GRPO 无放回抽题、模型分片、分词器、测试集和 ICEWS 图谱，不训练模型。请在同一个 Bash 会话中继续，分作业时要重新激活环境并设置上述路径变量。

### 2. 独立训练和测试 MultiTQ

```bash
bash b200/run.sh sft  "$BASE"    multitq "$MT/sft"
bash b200/run.sh dev  "$MT/sft"  multitq "$MT/dev-sft"
bash b200/run.sh grpo "$MT/sft"  multitq "$MT/grpo"
bash b200/run.sh dev  "$MT/grpo" multitq "$MT/dev-grpo"
bash b200/run.sh test "$MT/grpo" multitq "$MT/test-multitq"
```

### 3. 独立训练 CRON，测试 CRON 和 ICEWS

```bash
bash b200/run.sh sft  "$BASE"    cron  "$CR/sft"
bash b200/run.sh dev  "$CR/sft"  cron  "$CR/dev-sft"
bash b200/run.sh grpo "$CR/sft"  cron  "$CR/grpo"
bash b200/run.sh dev  "$CR/grpo" cron  "$CR/dev-grpo"
bash b200/run.sh test "$CR/grpo" cron  "$CR/test-cron"
bash b200/run.sh test "$CR/grpo" icews "$CR/test-icews"
```

示例固定使用各自 GRPO 检查点。若按验证集选模，先比较同一语料的 `dev-sft/report.json` 和 `dev-grpo/report.json`，再固定最终检查点。CRON 两次测试使用同一权重，禁止用 ICEWS 结果反向选模。每次新实验请更换 `RUN`，避免覆盖已有结果。

## 迁移包的文件结构

下列路径均相对解压目录。包内已放好 `data/`、`corpus/`、训练清单和检索器，接手人只需补齐基座。图中的星号表示实际文件名的一部分或者版本后缀。

```text
bilayer_b200/
├── README.md
├── SHA256SUMS
├── b200/{run.sh,requirements.txt,README.md}
├── models/
│   ├── Qwen3-4B-Instruct-2507/                 # 自备基座，两个 SFT 都从这里开始
│   └── e5-base-v2/                             # 已打包的词表检索器
├── bi_layer_agent/
│   ├── train_sft.py, train_grpo.py, eval.py    # 训练与评测入口
│   ├── preflight.json                           # 冻结的格式提示
│   └── runs/
│       ├── stage1/
│       │   ├── zero_leakage_audit.json          # 完整的文件锁和物理来源审计
│       │   ├── with_no_answer/sft.{standard,compact}.jsonl
│       │   ├── strict/
│       │   │   ├── sft.{standard,compact}.jsonl # 纯官方 SFT 对照
│       │   │   ├── {multitq,cron}.sft.jsonl     # 官方 SFT 来源题表
│       │   │   ├── {multitq,cron}.rl_s{1,2}.jsonl
│       │   │   └── grpo_plan.json               # 扩容版的分阶段抽题计划
│       │   ├── derived/                         # 拒答父记录、证明和回执
│       │   └── dev600.jsonl, multitq.dev.jsonl, cron.dev.jsonl
│       └── tempr1_clean/test/{multitq,cron}.historical.json
├── Temp-R1-vllm085/
│   ├── data/
│   │   ├── MultiTQ/{train_MULTITQ.json,dev.json,test.json}
│   │   └── TimelineKGQA/
│   │       ├── unified_kg_cron_questions_train.json
│   │       ├── unified_kg_cron_questions_all.json
│   │       ├── test_cron_questions.json
│   │       └── icews-actor-official-*/
│   │           ├── unified_kg_icews_actor.csv
│   │           └── test_icews_actor_questions.json
│   ├── corpus/{full_kg.jsonl,unified_kg_cron.csv}
│   └── verl/                                     # GRPO 损失依赖
└── checkpoints/qwen3-4b-independent/             # 运行后出现
    ├── multitq/{sft,dev-sft,grpo,dev-grpo,test-multitq}/
    └── cron/{sft,dev-sft,grpo,dev-grpo,test-cron,test-icews}/
```

### 哪些文件用于训练、验证和测试

| 用途 | MultiTQ | CRON | ICEWS |
|---|---|---|---|
| 官方训练来源核验 | `MultiTQ/train_MULTITQ.json` | `TimelineKGQA/unified_kg_cron_questions_train.json` | 不参与 |
| SFT 更新 | `with_no_answer/sft.standard.jsonl` 中的 `multitq` | 同一完整文件中的 `cron`，含派生拒答 | 不参与 |
| 在线 GRPO 更新 | `strict/multitq.rl_s1.jsonl` 和 `multitq.rl_s2.jsonl` | `strict/cron.rl_s1.jsonl` 和 `cron.rl_s2.jsonl` | 不参与 |
| 检索图谱 | `corpus/full_kg.jsonl` | `corpus/unified_kg_cron.csv` | `icews-actor-official-*/unified_kg_icews_actor.csv` |
| 验证选模 | `multitq.dev.jsonl`，取自 `MultiTQ/dev.json` | `cron.dev.jsonl`，取自 `unified_kg_cron_questions_all.json` 的 validation 划分 | 不参与 |
| 最终测试 | `MultiTQ/test.json` | `TimelineKGQA/test_cron_questions.json` | `icews-actor-official-*/test_icews_actor_questions.json` |

`dev600.jsonl` 合并了两套各 300 道的验证题，只用于验证。SFT 训练前先核验整份文件的 SHA-256 和来源，再按 `dataset` 在内存筛选。不要手工拆分 JSONL 或改动审计锁。两份提示词只选其一。SFT 的第三个参数可用 `all` 复现联合训练，省略时也默认 `all`。独立实验必须分别写 `multitq` 和 `cron`。

### 输出与测试口径

每个 SFT 和 GRPO 目录保存完整模型、分词器与 `bilayer.json`。SFT 的 `sft_dataset`、`sft_rows`、`sft_actions` 记录选择范围和每轮训练规模，`trained_rows` 与 `trained_actions` 为跨 epoch 实际累计值。GRPO 的 `training.jsonl` 记录每组奖励及是否更新。每次评测写入独立的 `report.json` 和 `predictions.jsonl`。

| 测试 | 原始记录 | 可计分 | Clean Test | 报告字段 |
|---|---:|---:|---:|---|
| MultiTQ 域内 | 54,584 | 54,584 | 54,583 | `test_views.official`、`test_views.clean` |
| CRON 域内 | 8,344 | 8,146 | 7,981 | `test_views.official`、`test_views.clean` |
| ICEWS 域外 | 14,621 | 14,541 | 不适用 | `domain=ood`、`summary.overall` |

域内双口径复用相同预测，历史重题清单仅用于划分统计。ICEWS 使用 108,005 条图谱事实，跳过 80 条缺少答案的记录。程序从 `preflight.json` 加载既有格式提示，评测时无需提供 ICEWS 训练题或单独的实体映射表。

## 训练参数和资源

- 本版默认使用全参数 BF16，优化器维护 FP32 主权重。SFT 默认 1 轮，8 次梯度累积。每轮只监督 assistant 的思考摘要和动作，系统提示、用户问题、图状态与证据均被掩码。
- GRPO 策略全参更新，计算 KL 使用冻结的同源 SFT 参考模型。每组 8 条轨迹，每条最多 10 轮。前 40% 只抽困难题，余下按 7 比 3 抽困难和简单题。跨阶段按同一语料的题号无放回采样。组内奖励相同时不更新参数。
- 本版候选题池为 MultiTQ 385,292 道、CRON 14,838 道。表中抽题量来自审计锁定的 `strict/grpo_plan.json`。没有扩容计划的历史包默认每套 300 步。在线轨迹量是计划值，训练结束后可从各自的 `training.jsonl` 统计实际更新。
- 默认完整计划较长。当前入口在整次 GRPO 完成后保存模型。先估算目标机吞吐、作业时限和磁盘空间。可用 `GRPO_STEPS=300 bash b200/run.sh grpo "$MT/sft" multitq "$MT/grpo-short"` 跑较短的独立实验。临时调小步数会改变实验规模，请记录实际值。
- 每个语料都要保留 SFT 和 GRPO 两套检查点。GPU 用于模型计算及 E5 词表建索引，在线查询与 FAISS 检索在 CPU 进行。默认 `DEVICE=cuda:0`，使用作业分配的可见设备编号。

## 对照实验和常见问题

| 需求 | 做法 |
|---|---|
| 只使用官方训练轨迹 | 对相应的 SFT 命令设置 `SFT_SOURCE=official`，MultiTQ 805 条、CRON 880 条 |
| 比较精简系统提示 | 对 SFT 命令设置 `PROMPT_VARIANT=compact`，GRPO 和评测从检查点继承 |
| 修改学习率或累计步数 | 设置 `SFT_LR`、`SFT_EPOCHS`、`SFT_ACCUM` 或 `GRPO_LR` |
| 缺少审计锁或 E5 | 核对当前目录含 `SHA256SUMS`、`bi_layer_agent/runs/stage1/zero_leakage_audit.json` 和 `models/e5-base-v2/`，从本版完整包重新解压 |
| 找不到模型权重 | `BASE` 要指向包含模型配置和权重的那一级，确认所有分片已复制，且符号链接在计算节点可用 |
| 数据集与检查点不符 | 检查 `bilayer.json`。脚本会拦截可识别的跨语料误用。ICEWS 接受 CRON 路线，联合 SFT 与旧检查点保留兼容性 |
| 哈希或来源校验失败 | 保留原始文件和报错，用匹配的归档及其校验文件重新解压。不要手改哈希或拼接不同版本的题表 |

## 维护者重新打包

在 [CGoT 源码仓库](https://github.com/Xming1001/CGoT) 根目录执行。下例假定 `Temp-R1-vllm085/`、`models/e5-base-v2/`、历史掩码和已终审的扩容题池按下列路径准备好。已有完整包的接手人可以跳过这一步。

```bash
export BILAYER_TEMPR1="$PWD/Temp-R1-vllm085"
export BILAYER_RUNS="$PWD/bi_layer_agent/runs"
export BILAYER_STAGE_DIR="$BILAYER_RUNS/stage1/rl_expanded"
export BILAYER_E5="$PWD/models/e5-base-v2"
export BILAYER_PACKAGE_DIR="$PWD/outputs/b200"
bash b200/pack.sh
```

`BILAYER_STAGE_DIR` 应指向直接包含 `strict/` 和 `zero_leakage_audit.json` 的目录。省略时使用 `$BILAYER_RUNS/stage1`。需要一个 `data/TimelineKGQA/icews-actor-official-*/` 子目录，内含上表的测试题和图谱。打包器逐文件写入 `SHA256SUMS`，输出正式包、同名 `.sha256` 和 `B200_FILES.json`。只含纯官方 SFT 的独立包使用 `bilayer_b200.official.tar.gz` 文件名。

解压后的 `b200/run.sh` 从包内读取数据和 E5，忽略源机器的路径覆盖。完整迁移包包含原始数据及第三方权重，请通过获授权的私有渠道分发。
