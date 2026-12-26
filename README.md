# BiLayer-R1

> [!IMPORTANT]
> **直接训练和评测需要完整迁移包 `bilayer_b200.tar.gz`、同名 `.sha256` 校验文件和本地 Qwen3-4B-Instruct-2507 基座。** 请向项目维护者索取本次支持 `grpo-pair` 的迁移包。仅克隆 GitHub 仓库无法直接开训。公开仓库提供源码和两份 SFT 对话，完整包另含审计锁、GRPO 题池、三套图谱、评测数据、E5 和所需的 `verl` 代码。基座权重需自行准备。
>
> **运行目录**为解压后的 `bilayer_b200/`。**模型推荐位置**为 `bilayer_b200/models/Qwen3-4B-Instruct-2507/`。**原始问答数据**在 `bilayer_b200/Temp-R1-vllm085/data/`，**实际训练题表**在 `bilayer_b200/bi_layer_agent/runs/stage1/`。

## 合作者快速开始

**两次独立 SFT，四次 GRPO。** MultiTQ 和 CRON 分别从同一原始基座全参微调一次。每份 SFT 权重各启动两次独立 GRPO，分别使用修改前的 v4 奖励和修改后的 v5 奖励。两个版本都从该数据集的 SFT 检查点加载策略和冻结的 KL 参考模型。

| GRPO 任务 | 共享的 SFT 起点 | 训练奖励 | 输出目录（相对 `$RUN`） | 测试集 |
|---|---|---|---|---|
| MultiTQ v4 | MultiTQ 805 条，4,758 个动作 | 修改前 | `multitq/grpo/v4` | MultiTQ |
| MultiTQ v5 | 同一份 MultiTQ SFT | 修改后 | `multitq/grpo/v5` | MultiTQ |
| CRON v4 | CRON 951 条，5,368 个动作 | 修改前 | `cron/grpo/v4` | CRON 和 ICEWS |
| CRON v5 | 同一份 CRON SFT | 修改后 | `cron/grpo/v5` | CRON 和 ICEWS |

**每次 GRPO 默认 500 步 × 16 题 × 8 条轨迹，共 8,000 道不同题、64,000 条在线轨迹。** 四次共计划 256,000 条轨迹。同一数据集的两个版本使用完全相同的题目和顺序，轨迹各自在线生成。每 100 步保存完整检查点到 `step-<N>/`。每次 GRPO 都包含难题与混排两个课程阶段。

CRON 的 951 条含 880 条官方原题和 71 条审核通过的派生拒答。ICEWS 只用于域外测试，不参加 SFT、GRPO 或选模。无需调教师 API 或提前生成轨迹。

### 奖励对照的范围

| 训练奖励项 | v4（修改前，`a150aec`） | v5（修改后，`7df5c46`） |
|---|---|---|
| 最终答对且溯源通过时的软错误 | 免扣 | 每次扣 0.02 |
| 符号读出得到 `No Answer` | 溯源门控为 0.1 | 交集或并集经运算、全体绑定与指定事件核验后为 1，否则为 0.1 |
| 开放区间对的答案分 | 按原标签匹配 | 边界时间戳与对应的图谱原词等价 |

两路都用单答案 EM、多答案 Set-F1。共同固定新版 SFT、图环境、12 轮预算、软错误轮次的损失掩码、组内优势公式、题池和种子 42。开发及测试都使用同一套新版指标，比较同一数据集的 EM、F1、协议错误率和误拒答率。训练奖励本身的数值口径有变化。这里比较的是奖励函数，未回退其他代码到旧版本。

**默认 GRPO 题目构成**（本包，种子 42）为 MultiTQ 8,000 道官方题、CRON 7,960 道官方题加 40 道独立拒答（0.5%）。交集和并集两类合计 40 道正例、40 道拒答。两套都用纯官方数据做对照时，先设置 `export SFT_SOURCE=official GRPO_SOURCE=official`，再从基座分别训练。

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
export SFT_SOURCE="${SFT_SOURCE:-auto}" PROMPT_VARIANT=standard
export GRPO_STEPS=500 GRPO_BATCH_SIZE=16 GRPO_GROUP_SIZE=8 GRPO_SAVE_EVERY=100
export GRPO_FULL_POOL=0
export GRPO_SOURCE="${GRPO_SOURCE:-auto}"
export GRPO_ROLLOUT_BACKEND=auto GRPO_MICRO_BATCH_SIZE=4 GRPO_REF_BATCH_SIZE=8
bash b200/run.sh check "$BASE"
```

使用已有的 B200 环境时可跳过新建虚拟环境和重装 PyTorch。安装命令参见 [PyTorch 官方版本表](https://pytorch.org/get-started/previous-versions/)。`check` 核对文件哈希、来源与交集、SFT 分组、GRPO 无放回抽题、模型分片、分词器、测试集和 ICEWS 图谱，不训练模型。请在同一个 Bash 会话中继续，分作业时要重新激活环境并设置上述路径变量。

### 2. 分别完成两次 SFT

```bash
bash b200/run.sh sft "$BASE"   multitq "$MT/sft"
bash b200/run.sh dev "$MT/sft" multitq "$MT/dev-sft"
bash b200/run.sh sft "$BASE"   cron    "$CR/sft"
bash b200/run.sh dev "$CR/sft" cron    "$CR/dev-sft"
```

### 3. 从两份 SFT 权重分别启动四次 GRPO

每条 `grpo-pair` 命令在同一张已分配的 GPU 上依次启动两个独立进程。第二个进程重新从同一 SFT 起步。使用空的输出目录。已有匹配的独立 SFT 时可以直接从这里开始。

```bash
bash b200/run.sh grpo-pair "$MT/sft" multitq "$MT/grpo"
bash b200/run.sh grpo-pair "$CR/sft" cron    "$CR/grpo"
```

需要拆成四个独立作业时，改用下面四条命令。与上面的配对命令二选一。单独运行 `grpo` 时 `GRPO_REWARD_PROFILE` 默认 `v5`，对应 Python 参数 `--reward-profile v5`。

```bash
GRPO_REWARD_PROFILE=v4 bash b200/run.sh grpo "$MT/sft" multitq "$MT/grpo/v4"
GRPO_REWARD_PROFILE=v5 bash b200/run.sh grpo "$MT/sft" multitq "$MT/grpo/v5"
GRPO_REWARD_PROFILE=v4 bash b200/run.sh grpo "$CR/sft" cron    "$CR/grpo/v4"
GRPO_REWARD_PROFILE=v5 bash b200/run.sh grpo "$CR/sft" cron    "$CR/grpo/v5"
```

### 4. 分别验证四份检查点并评测

```bash
for profile in v4 v5; do
    bash b200/run.sh dev  "$MT/grpo/$profile" multitq "$MT/dev-grpo/$profile"
    bash b200/run.sh test "$MT/grpo/$profile" multitq "$MT/test-multitq/$profile"
    bash b200/run.sh dev  "$CR/grpo/$profile" cron    "$CR/dev-grpo/$profile"
    bash b200/run.sh test "$CR/grpo/$profile" cron    "$CR/test-cron/$profile"
    bash b200/run.sh test "$CR/grpo/$profile" icews   "$CR/test-icews/$profile"
done
```

示例使用每次训练的最终权重。若需选模，两路采用相同的域内验证规则。每个 CRON 版本用同一份已选权重测 CRON 和 ICEWS。禁止用 ICEWS 结果反向选模。每次新实验请更换 `RUN`。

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
│   ├── rollout.py, vllm_policy.py              # 批量环境交互和 vLLM 权重同步
│   ├── readout.py, rl_refusal.py               # 图读出与独立的 CRON 拒答审计
│   ├── preflight.json                           # 冻结的格式提示
│   └── runs/
│       ├── stage1/
│       │   ├── zero_leakage_audit.json          # 完整的文件锁和物理来源审计
│       │   ├── with_no_answer/sft.{standard,compact}.jsonl
│       │   ├── strict/
│       │   │   ├── sft.{standard,compact}.jsonl # 纯官方 SFT 对照
│       │   │   ├── {multitq,cron}.sft.jsonl     # 官方 SFT 来源题表
│       │   │   ├── {multitq,cron}.rl_s{1,2}.jsonl
│       │   │   └── grpo_plan.json               # 显式全池模式的审计上限
│       │   ├── derived/                         # SFT 拒答父记录、证明和回执
│       │   ├── rl_refusal/{cron.jsonl,proofs.jsonl,audit.json}  # RL 专用候选、证明与锁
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
    ├── multitq/
    │   ├── {sft,dev-sft}/
    │   └── {grpo,dev-grpo,test-multitq}/{v4,v5}/
    └── cron/
        ├── {sft,dev-sft}/
        └── {grpo,dev-grpo,test-cron,test-icews}/{v4,v5}/
```

### 哪些文件用于训练、验证和测试

| 用途 | MultiTQ | CRON | ICEWS |
|---|---|---|---|
| 官方训练来源核验 | `MultiTQ/train_MULTITQ.json` | `TimelineKGQA/unified_kg_cron_questions_train.json` | 不参与 |
| SFT 更新 | `with_no_answer/sft.standard.jsonl` 中的 `multitq` | 同一完整文件中的 `cron`，含派生拒答 | 不参与 |
| 在线 GRPO 更新 | `strict/multitq.rl_s1.jsonl` 和 `multitq.rl_s2.jsonl` | `strict/cron.rl_s1.jsonl` 和 `cron.rl_s2.jsonl`，默认按比例选入 `rl_refusal/cron.jsonl` 的题目 | 不参与 |
| 检索图谱 | `corpus/full_kg.jsonl` | `corpus/unified_kg_cron.csv` | `icews-actor-official-*/unified_kg_icews_actor.csv` |
| 验证选模 | `multitq.dev.jsonl`，取自 `MultiTQ/dev.json` | `cron.dev.jsonl`，取自 `unified_kg_cron_questions_all.json` 的 validation 划分 | 不参与 |
| 最终测试 | `MultiTQ/test.json` | `TimelineKGQA/test_cron_questions.json` | `icews-actor-official-*/test_icews_actor_questions.json` |

`dev600.jsonl` 合并了两套各 300 道的验证题，只用于验证。SFT 训练前先核验整份文件的 SHA-256 和来源，再按 `dataset` 在内存筛选。不要手工拆分 JSONL 或改动审计锁。两份提示词只选其一。SFT 的第三个参数可用 `all` 复现联合训练，省略时也默认 `all`。独立实验必须分别写 `multitq` 和 `cron`。

### 输出与测试口径

每个 SFT 和 GRPO 目录保存完整模型、分词器与 `bilayer.json`。SFT 的 `sft_dataset`、`sft_rows`、`sft_actions` 记录选择范围和每轮训练规模，`trained_rows` 与 `trained_actions` 为跨 epoch 实际累计值。GRPO 的 `training.jsonl` 每步一行，记录 `dataset`、`reward_profile`、`step`、`stage`、16 个 `question_ids`、各题的 8 个奖励、`active_questions`、`mean_reward`、`loss` 和 `updated`。每次评测写入独立的 `report.json` 和 `predictions.jsonl`。

| 测试 | 原始记录 | 可计分 | 含 JSON `null` | Clean Test | 报告字段 |
|---|---:|---:|---:|---:|---|
| MultiTQ 域内 | 54,584 | 54,584 | 0 | 54,583 | `test_views.official`、`test_views.clean` |
| CRON 域内 | 8,344 | 8,344 | 198 | 8,179 | `test_views.official`、`test_views.clean` |
| ICEWS 域外 | 14,621 | 14,621 | 80 | 不适用 | `domain=ood`、`summary.overall` |

**官方测试的 77,549 道题全部计分。** CRON 另有 1,529 道文本 `No Answer`，ICEWS 另有 622 道。标准答案为 JSON `null` 或 `No Answer` 时，合法动作 `<answer>no answer</answer>`、`<answer>No Answer</answer>` 和 `<answer>null</answer>` 均算正确，忽略大小写。空输出、超轮次未作答、非法动作都保留在分母中，答案指标计零。真正缺失答案字段会触发错误。`test_counts.null_answers` 和 `summary.null_answer` 分别给出显式 JSON `null` 的题数和分项成绩。`grounded_correct` 另行检查证据。

域内双口径复用相同预测。Clean Test 仅移除冻结的历史重题，MultiTQ 1 道、CRON 165 道。ICEWS 使用 108,005 条图谱事实。程序从 `preflight.json` 加载既有格式提示，评测时无需提供 ICEWS 训练题或单独的实体映射表。

### 图读出与纠错

模型通过 `probe` 查单边、`slice` 筛选、`evolve` 绑定证据。最终可以提交文本或符号操作。例如 `<answer>{"op":"project","var":"?x"}</answer>` 返回完整去重实体集合，`<answer>{"op":"intersection","edges":["e1","e2"]}</answer>` 计算共同区间。优先按 `var` 投影，翻转边方向也沿用同一变量。若同时给出合法的 `field` 和 `var`，以变量为准。空交集和断开的单区间并集直接返回 `No Answer`，需要全部分段时用 `components=true`。

原始时间标签保留在证据和状态中。计分只在完整区间对中，将左侧的 `beginning of time`、右侧的 `end of time` 与相应边界时间戳视为等价，单端点保持原有口径。可修正错误会收到 `<error>`，每题最多两次，每次占用一轮。最终答案完全正确且通过溯源时，v4 免扣纠错分，v5 每次扣 0.02。其余非致命情况下每次扣 0.03。详细操作见 [设计说明](DESIGN.md)。

本包中的 1,756 条 SFT 均从原始动作在新版环境中离线重放。检索统一为 `probe` 和 `slice`，环境重新生成全部证据和图状态。仅在绑定图的读出与原文等价、终态计分和证据溯源满分、全新环境重放一致时改写最终动作。交集与并集的 71 条派生拒答也用对应的符号操作，逐条核对原始事件与全图证明。其他无法确认等价的回答保留文本。标准版与精简版共享同一组动作和回执。每轮保留原有摘要，只有 assistant 内容参与损失。

GRPO 对未通过溯源的答案只保留 10% 的答案分。图进度只统计终态仍有证据的不同 `BOUND` 边及时间窗口收紧情况。有答案时误报 `No Answer` 或 `null` 会失去格式分和进度分，并额外扣 0.10。正确拒答仍按答案和证据计分。

可在 GRPO 的 `training.jsonl` 查看 `symbolic_answers`、`soft_errors`、`recovered_episodes`、`grounded_refusals` 与 `false_refusals`。评测报告的 `false_refusal_rate` 以有答案的题数为分母。

### GRPO 调度与中断续跑

`check` 分别预检四个 GRPO 任务，逐数据集比对两个版本的 `schedule_sha256` 和所有调度参数。摘要按顺序覆盖阶段、题号和题干。`bilayer.json` 记录 `reward_profile`、`schedule_sha256` 和 SFT 数据文件的 `sft_sha256`。同一数据集的两个版本应共享后两项。配对命令仅接受对应数据集的独立全参 SFT。

每个任务独立按 **500 × 16 × 8** 调度。`check` 和 `grpo` 使用相同的环境变量。`GRPO_STEPS=500` 控制批次数，`GRPO_BATCH_SIZE=16` 控制每批题数，`GRPO_GROUP_SIZE=8` 控制每题轨迹数，`GRPO_SAVE_EVERY=100` 控制保存间隔。`check` 输出的 `total_questions`、`unique_ids` 和 `unique_questions` 应均为 8,000，`total_rollouts` 应为 64,000。两阶段跨题号与规范化题干去重。

`GRPO_SOURCE=auto` 在本包的 CRON 默认课程中，从独立审计的 160 道候选里无放回选入 40 道拒答。目标数为总题数乘以 0.5% 后向下取整，按阶段题数分配。默认每个拒答批次只有 1 道拒答，相邻间隔 12 或 13 批。选择时优先避免事件复用，未选中的候选不会产生 rollout。40 道拒答共用到 100 个不同的事件，各出现一次。它们的 100 道物理 train 父题均从此次调度中排除。

| CRON 默认课程 | 总题数 | 官方题 | 其中交集和并集正例 | 派生拒答 |
|---|---:|---:|---:|---:|
| 第一阶段 | 3,200 | 3,184 | 16 | 16 |
| 第二阶段 | 4,800 | 4,776 | 24 | 24 |

种子 42 下，原先的 38 道交集和并集正例保留原位置，另从未使用的官方难题中补入 2 道。1:1 指这两类运算的合计比例，各细分桶可能不同。修改种子或批量后按实际可用题补正例，保留原抽中的正例。`check` 按阶段、难度和运算报告 `positive_interval_buckets` 与 `refusal_buckets`。检查 `refusals_by_stage`、`refusal_batch_gaps`、`refusal_distinct_events`、`max_refusal_event_uses` 可核对题数、批次间隔与事件复用。

只消融 GRPO 拒答时，使用同一份 SFT 检查点，设置 `GRPO_SOURCE=official`，另选新的 GRPO 输出目录。此模式恢复原始官方抽样，CRON 为 8,000 道官方题。显式设 `GRPO_SOURCE=with_no_answer` 要求 CRON 拒答池齐备。全池调度和 MultiTQ 只使用官方题。续跑须保持题源、种子和批次配置一致。

| 阶段 | 步数范围 | 难题 | 简单题 | 在线轨迹 |
|---|---:|---:|---:|---:|
| Stage 1 | 1–200 | 3,200 | 0 | 25,600 |
| Stage 2 | 201–500 | 3,360 | 1,440 | 38,400 |

每题在自己的 8 条轨迹内计算优势 `A = (R - 组内均值) / max(组内样本标准差, 0.25)`，组内同分的题跳过。前缀一致的多轮历史合并为一条序列，只计算模型生成的有效动作 token 的损失。触发 `<error>` 的轮次保留在后续输入中，整轮摘要和动作都从策略损失、KL 和有效轮数分母中排除。纠错后的合法动作正常学习。先对每轮 token 取平均，再对各轮、各轨迹、各有效题取平均。默认单次前向且关闭 dropout 时复用当前策略的 `logp.detach()` 作为旧策略。整批只裁剪一次梯度并更新一次。全批零优势时记录 `updated=false`，不执行优化器更新，也不补抽题。`bilayer.json` 的 `steps` 记录已处理批次，`updated_steps` 记录实际更新次数。

默认在 GRPO 输出目录下生成 `step-100/`、`step-200/`、`step-300/`、`step-400/`、`step-500/`。每份均含完整权重、分词器、`bilayer.json` 和截至该步的 `training.jsonl`。最后还会在输出根目录保存最终模型，每个任务请预留六份 GRPO 权重的空间。`GRPO_SAVE_EVERY=0` 可关闭中间保存。

若 MultiTQ 在第 200 步保存后中断，用原来的 SFT 检查点作冻结参考，指定最后一份完整的中间目录，写入**新的输出目录**。保持原奖励版本、总步数、批量、种子和课程配置。请用单任务 `grpo` 恢复中断的一路。`grpo-pair` 禁止传入 `GRPO_RESUME_FROM`。缺少奖励版本标记的历史 GRPO 检查点不能混入对照续训。程序核对历史题号与调度顺序，保留前 200 步日志，从第 201 步继续。**恢复的是模型权重和抽题进度，优化器和随机数状态会重新初始化**，结果可能与连续训练不同。

```bash
GRPO_REWARD_PROFILE=v4 GRPO_RESUME_FROM="$MT/grpo/v4/step-200" bash b200/run.sh grpo "$MT/sft" multitq "$MT/grpo-continued/v4"
```

可选的 `GRPO_FULL_POOL=1` 对应 Python 的 `--full-pool`，按 `strict/grpo_plan.json` 的题数上限取完整批次。16 题一批时，MultiTQ 为 7,827 步、125,232 题，CRON 为 914 步、14,624 题。复现旧版单题调度上限可同时设置 `GRPO_BATCH_SIZE=1`，分别抽 125,244 和 14,628 题。常规实验沿用默认的 `GRPO_FULL_POOL=0`。

### 批量采样与显存配置

开发集和测试集共用批量评测入口。默认 `EVAL_BACKEND=auto`，适配时由 vLLM 直接加载一份检查点，其他环境用 HF 分批生成。显式指定 `EVAL_BACKEND=vllm` 可要求使用 vLLM。推理引擎启动后的异常直接报错。一次推进最多 `EVAL_BATCH_SIZE=128` 道题，HF 每次生成上限为 `EVAL_HF_BATCH_SIZE=8`。评测的 vLLM 显存占比由 `EVAL_VLLM_MEMORY_FRACTION=0.8` 单独控制。预测按原题顺序保存，`report.json` 记录实际的 `eval_backend`、`eval_batch_size` 和 `query_device`。域内的两种计分口径使用同一份预测。

每步先为 16 道题各创建 8 个独立图环境。首轮一起提交 128 个请求，后续每轮只提交未结束的轨迹。每个动作之后都由环境执行检索或更新图。历史保留实际采样的 token ID，避免重新编码特殊分隔符导致整批退出。协议错误只影响对应轨迹。

| 环境变量 | 默认值 | 用途 |
|---|---:|---|
| `MAX_TURNS` | 12 | GRPO 和评测的每条轨迹最多交互 12 轮，包含至多两轮软错误。SFT 和自检也读取该上限。复现旧预算可设为 10 |
| `GRPO_ROLLOUT_BACKEND` | `auto` | 在单卡全参、`cuda:0`、vLLM 0.11.x 且分配器兼容时选 `vllm`，其余配置选 `hf`。显式指定 `vllm` 可在配置不兼容时直接报错 |
| `VLLM_MEMORY_FRACTION` | 0.25 | vLLM 显存预算占整卡的比例。需为策略、参考模型、优化器和 E5 留出空间 |
| `VLLM_MAX_MODEL_LEN` | 16384 | vLLM 单条序列的上下文上限，同时受模型自身上限约束。已无生成空间的轨迹按协议错误结束 |
| `GRPO_HF_BATCH_SIZE` | 8 | HF 后端按提示长度分批，每批最多生成的序列数 |
| `GRPO_MICRO_BATCH_SIZE` | 4 | 策略每次前向和反向的序列数 |
| `GRPO_REF_BATCH_SIZE` | 8 | 冻结参考模型每次无梯度前向的序列数 |
| `BILAYER_RETRIEVER_DEVICE` | 跟随 `DEVICE` | E5 建索引后常驻该设备，支持原生 BF16 的 GPU 使用 BF16。可设 `cpu` 使用 FP32。FAISS 及最多 131,072 个查询向量留在主机内存 |

B200 建议在作业中只暴露一张 GPU，使用随包依赖。脚本按 [vLLM 0.11.0 的依赖](https://github.com/vllm-project/vllm/blob/v0.11.0/requirements/cuda.txt) 配合 PyTorch 2.8。使用 [vLLM 睡眠模式](https://docs.vllm.ai/en/v0.11.0/features/sleep_mode.html) 时，请在启动进程前从 PyTorch 分配器配置中移除 `expandable_segments:True`。每批采样前在同一进程同步当前策略权重，再启用 KV 缓存。采样结束执行 `sleep(level=2)` 释放推理权重和缓存，然后由 PyTorch 更新参数。同步缺失权重时立即报错，避免用过期策略采样。

`check` 报告所选后端并在选中 vLLM 时检查 Python 接口，不分配推理引擎。正式作业可从 `training.jsonl` 读取 `rollout_backend`、`rollout_seconds`（含同步、交互和评分）、`update_seconds`、`generated_tokens`、`action_turns` 和 `protocol_errors`。显存紧张时先调低对应阶段的微批量，保持 16 题和每题 8 条轨迹不变。需要更早保存时可设 `GRPO_SAVE_EVERY=25`，只有日志无法恢复模型权重。

## 项目与源码仓库

用双层证据图回答时序知识图谱问题。模型把问题拆成查询边，向图谱检索事实，绑定证据并修正查询，再根据时间关系给出答案。结构层保留实体和关系，时间线层记录同一事实的多段时间、交集、间隔与顺序。

![双层证据图及 SFT、GRPO 训练流程](docs/bi_layer_agent_overview.jpg)

[架构与协议](DESIGN.md) · [B200 运行说明](b200/README.md) · [分桶留存](reports/RETENTION.md) · [审计摘要](reports/zero_leakage_audit.json)

## SFT 数据

当前版本只提供**正式含拒答版**，共 **1,756 道独立训练题、10,126 个监督动作**。其中 MultiTQ 805 条、原生 CRON 880 条、由 CRON 训练记录派生且通过重放的 No Answer 71 条。拒答占整体 4.04%，占 CRON 7.47%。

| 文件 | 条数 | 用途 |
|---|---:|---|
| [sft.standard.jsonl](sft/with_no_answer/sft.standard.jsonl) | 1,756 | 默认标准提示词 |
| [sft.compact.jsonl](sft/with_no_answer/sft.compact.jsonl) | 1,756 | 精简提示词对照 |

**训练时二选一。** 两份文件的题目、顺序、环境反馈、模型动作和损失掩码完全一致，只有系统提示词与 `prompt_variant` 不同。每行是一个独立 JSON 对象，`messages` 内仅 assistant 消息的 `loss_mask` 为 1。请勿把来源字段、审计信息或参考标注拼入对话。

从仓库根目录运行以下命令，可以只用 Python 标准库和 Git 比对已提交文件的 SHA-256，并扫描发布内容。

```bash
python -B -m scripts.check_release --head
```

原始语料、GRPO 题池、其他 SFT 版本、完整审计锁、请求日志、模型权重和迁移包均不在当前发布清单内。公开 JSONL 可以独立读取。使用本仓库的严格训练入口时，还须按下文准备通过终审的完整实验目录或对应迁移包。[报告口径](reports/README.md)区分原生题与派生题。

## GitHub 源码目录

| 路径 | 用途 |
|---|---|
| `sft/with_no_answer/` | 正式含拒答版训练对话，标准版与精简版各一份 |
| `bi_layer_agent/` | 时间表示、图更新、检索、环境、奖励、采样、审计、训练和评测 |
| `bi_layer_agent/PROMPT_BILAYER_AGENT.md` | 原始规约及标准学生提示词，保留第 3 节供历史文件校验，新协议见 `prompts.py` |
| `bi_layer_agent/preflight.json` | 去除原始样例的格式校准及预检摘要 |
| `tests/` | 图、环境、采样、来源、基座兼容和双口径评测测试 |
| `scripts/` | 原题池对齐和发布前检查 |
| `slurm/` | 合成、失败题补采、独立重放、增量扩容与导出模板 |
| `b200/` | 打包、校验、全参训练和评测入口 |
| `reports/` | 聚合统计。真实审计锁随相应私有数据生成 |

## 从源码准备实验数据（维护者）

已有完整迁移包的合作者可跳过下文的题池重建、合成与打包。以下命令均从 GitHub 源码仓库根目录执行。建议使用 Python 3.10 或 3.11。先安装与目标 GPU 和驱动匹配的 PyTorch，B200 的安装示例见[部署文档](b200/README.md)。完整训练依赖与本实验一致的 Temp-R1 复现工程，其中包含 `verl` 和用于重建原题池的 `search_r1`。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
# 按当前机器的驱动安装 PyTorch 后继续
python -m pip install -r requirements.txt
```

## 数据与本地路径

保留原项目中的 [TimelineKGQA 许可声明](docs/TimelineKGQA-LICENSE.md)。

从 [MultiTQ 官方数据目录](https://github.com/czy1999/MultiTQ/tree/main/data) 和 [TimelineKGQA 官方数据目录](https://github.com/PascalSun/TimelineKGQA/tree/main/Datasets) 获取授权数据。CRON 使用 TimelineKGQA 生成的 CronQuestions 图谱问答。以下文件名是本复现版读取的布局。上游压缩包、字段名和划分可能不同，先保留原始 ID 和顺序，再按本地复现版准备对应文件。不能把汇总文件的 train 行直接当成专用训练文件。

```text
Temp-R1-vllm085/
├── data/
│   ├── MultiTQ/{train_MULTITQ.json,dev.json,test.json}
│   └── TimelineKGQA/
│       ├── unified_kg_cron_questions_train.json
│       ├── unified_kg_cron_questions_all.json
│       └── test_cron_questions.json
├── corpus/{full_kg.jsonl,unified_kg_cron.csv}
├── verl/
├── search_r1/
└── LICENSE
```

完整打包需要 `data/TimelineKGQA/icews-actor-official-*/` 中的 `unified_kg_icews_actor.csv` 和 `test_icews_actor_questions.json`。仅在重新校准 ICEWS 格式提示时需要额外的 `unified_kg_icews_actor_questions_all.json`。

```bash
export BILAYER_TEMPR1="$PWD/Temp-R1-vllm085"
export BILAYER_RUNS="$PWD/bi_layer_agent/runs"
export BILAYER_MODEL="$PWD/models/Qwen3-4B-Instruct-2507"
export BILAYER_E5="$PWD/models/e5-base-v2"
export PYTHON_BIN="$(command -v python)"
mkdir -p "$BILAYER_RUNS/preflight"
for d in multitq cron; do
    python -B -m bi_layer_agent.preflight --dataset "$d" --split test \
        --output "$BILAYER_RUNS/preflight/$d.json"
done
```

| 参数或环境变量 | 说明 |
|---|---|
| `BILAYER_TEMPR1` | 外部复现工程根目录，默认仓库下的 `Temp-R1-vllm085/` |
| `BILAYER_DATA`、`BILAYER_CORPUS` | 独立覆盖工程中的 `data/` 与 `corpus/`，可直接指向已有数据 |
| `BILAYER_RUNS` | 生成对齐表、审计、账本与训练集的根目录，建议为新实验使用空目录 |
| `BILAYER_STAGE_DIR` | 可指定已经终审的运行目录，默认是 `$BILAYER_RUNS/stage1`。扩容版使用该目录内的 `rl_expanded/` |
| `BILAYER_TEST_MASKS` | 历史重题清单目录，默认为 `$BILAYER_RUNS/tempr1_clean/test` |
| `BILAYER_MODEL`、`BILAYER_E5` | 采样计长的学生分词器所在目录及 E5 本地权重目录。模型推理也支持 `--model` 和 `--e5` |
| `PYTHON_BIN`、`BILAYER_WORKERS`、`BILAYER_RETRIEVER_DEVICE` | 作业 Python 解释器、并发量与 E5 建索引和编码查询的设备 |

### 对齐与零泄漏审计

精确复现原题池需要已获授权的 Temp-R1 对齐材料。已有 `tempr1_alignment/` 的用户可以直接复用该目录并从 `clean_splits` 开始。缺少历史对齐材料时，仍可运行官方数据预检和单独的图环境测试。仅凭公开 QA 文件无法还原旧实验的选择顺序或历史测试重题清单。

- `BILAYER_TOP20` 默认指向 `$BILAYER_TEMPR1/outputs/sft-top20`。需提供 `multitq_sft_train.json`、`cron_sft_train.json`、`cron_no_answer_sft_50.json`。对齐只使用人类问题、角色顺序与来源字段，旧回答不会变成新轨迹。
- `BILAYER_SEARCH` 默认使用数据目录。下面的 `multitq_search2/` 需有 `train_multiple.parquet`、`train_all.parquet`、`test_all.parquet`，`timelinekgqa_cron_search/` 需有 `train_all.parquet` 和 `test_all.parquet`。
- `BILAYER_CRON_MIX` 默认读取 `timelinekgqa_cron_search/train_complex_medium_1to1.parquet`。`BILAYER_CRON_FIXED` 默认读取 `$BILAYER_DATA/cron-fixed-600/temp_r1.parquet`，只用于核对历史分布。新 Dev600 来自官方验证集。

```bash
python -B -m scripts.align_tempr1
python -B -m bi_layer_agent.clean_splits
python -B -m bi_layer_agent.zero_leakage_audit --build
python -B -m bi_layer_agent.zero_leakage_audit --verify-only
export BILAYER_TEST_MASKS="$BILAYER_RUNS/tempr1_clean/test"
for d in multitq cron; do
    python -B -m bi_layer_agent.eval --dataset "$d" --split test \
        --build-test-manifest --output "$BILAYER_TEST_MASKS"
done
```

首次构建使用 `--build`，复核已有题表只用 `--verify-only`。脚本逐条核对原文件、行号、ID、字段与记录哈希，并对规范化题干和来源 ID 分别检查 SFT 与 Val、SFT 与 Test、GRPO 与 Val、GRPO 与 Test、SFT 与 GRPO、Dev600 与 Test 六组交集。Dev600 只用于选模。历史掩码对固定数据版本设置了数量校验，版本不同时应先排查数据来源。

## 合成、重放和导出

在仓库根目录执行 `sbatch`。脚本使用当前环境中的数据和模型路径。请将 `GPU_PARTITION` 和 `CPU_PARTITION` 设为所在集群的可用分区。脚本需要 Bash、Slurm、`flock`、GNU tar 和 `sha256sum`。

教师采样会向外部服务发送题面与可见的交互上下文并产生费用。确认数据授权与预算后再提交。用调度器的密钥管理功能注入 `OPENAI_API_KEY`，也可用 `BILAYER_ENV_FILE` 指向仓库外的私有配置文件。不要在命令行、脚本或日志里写密钥值。模板沿用原实验的 `gpt-6.1-terra`，需账户实际有权使用。自建 Chat 接口由 `--teacher-url` 和单独的 `BILAYER_CHAT_API_KEY` 指定。

以下命令分阶段运行，每个阶段等待其依赖的作业成功结束。两路主合成互相独立。预算参数是同一账本累计的请求数和 token 阈值，应按可用额度自行设定。超过阈值后停止派发，已发出的请求仍可能返回。恢复时使用相同输出目录和新的累计预算。

```bash
sbatch --partition="$GPU_PARTITION" slurm/synthesis.sbatch multitq "$MT_CALLS" "$MT_TOKENS"
sbatch --partition="$GPU_PARTITION" slurm/synthesis.sbatch cron "$CRON_CALLS" "$CRON_TOKENS"
# 两个主合成作业结束后
sbatch --partition="$GPU_PARTITION" slurm/replay.sbatch multitq primary
sbatch --partition="$GPU_PARTITION" slurm/replay.sbatch cron primary
# 首轮 CRON 重放后，仅补采仍失败的题，脚本自动重放补采结果
sbatch --partition="$GPU_PARTITION" slurm/delta.sbatch "$DELTA_CALLS" "$DELTA_TOKENS"
# 所有原生题重放完成后，导出并解包校验纯官方包
sbatch --partition="$CPU_PARTITION" slurm/export.sbatch export
```

`--resume` 支持空账本和断点恢复。不得合并不同版本的账本。原实验的定向扩容模板 `slurm/extend_multitq.sbatch` 只适用于完整的 1,404 条首版私有快照，需有 `stage1/v1_1404/` 内的原题表、账本、重放结果和审计文件。模板按种子 20261216 迁移 480 道题并同步从两阶段 GRPO 题池去重。新实验无需使用此历史扩容步骤。

### 可选的 CRON 派生拒答

专用 CRON train 没有原生 No Answer。以下流程从物理 train 父记录构造独立题单。先完成上面的纯官方版，随后逐行等待作业成功。独立版的输入、请求与重放放在 `stage1/derived/`，GRPO 不复用这些 SFT 派生题。

```bash
sbatch --partition="$CPU_PARTITION" slurm/prepare_no_answer.sbatch --build
sbatch --partition="$GPU_PARTITION" slurm/no_answer.sbatch "$NA_CALLS" "$NA_TOKENS"
sbatch --partition="$GPU_PARTITION" slurm/replay.sbatch cron primary derived
sbatch --partition="$CPU_PARTITION" slurm/export.sbatch supplement
sbatch --partition="$CPU_PARTITION" slurm/export.sbatch mixed
# 最终发布前再次只读复核
python -B -m bi_layer_agent.zero_leakage_audit --final --verify-only
```

标准版与精简版各自包含相同题目。每轮有非空 `<think>` 与单个动作，仅 assistant 部分参与监督。正式含拒答版已经包含全部纯官方轨迹，不要再拼接训练。工程目录下的 `RETENTION.md`、`zero_leakage_audit.json` 和 `B200_FILES*.json` 记录本次真实运行结果。可以用 `bash b200/pack.sh` 从已完成终审的目录单独重新打包。

### 从旧版已终审数据离线刷新 SFT

在源码仓库中，先按下节准备完整的扩容题池。仅当旧版 `with_no_answer/` 使用原始文本协议或 `graph-readout-v1` 时需要执行此迁移。已拿到新版完整包的接手人直接使用包内数据即可。无需教师、API 凭据或旧请求日志。以下命令在已分配的计算资源内运行，两个数据集的重放可独立调度。默认使用 CPU 的本地 E5。此次重放 MultiTQ 用 CPU FP32，CRON 用 GPU BF16。检索精度变化可能改变候选排序，旧动作中的组号将指向不同证据。若有一条重放不通过，整批停止导出。

```bash
export OLD_STAGE="$BILAYER_RUNS/stage1/rl_expanded"
export REFRESH_WORK="$BILAYER_RUNS/sft_replay_v5"
export BILAYER_MODEL="$PWD/models/Qwen3-4B-Instruct-2507"
export BILAYER_E5="$PWD/models/e5-base-v2"
for ds in multitq cron; do
    replay_device=cpu
    if [[ "$ds" == cron ]]; then replay_device=cuda:0; fi
    python -B -m bi_layer_agent.refresh_sft --root "$OLD_STAGE" --work "$REFRESH_WORK" --dataset "$ds" --device "$replay_device"
done
export BILAYER_STAGE_DIR="$BILAYER_RUNS/stage1/rl_refreshed_v5"
python -B -m bi_layer_agent.refresh_sft --root "$OLD_STAGE" --work "$REFRESH_WORK" --assemble "$BILAYER_STAGE_DIR"
python -B -m bi_layer_agent.zero_leakage_audit --final --verify-only
```

输出目录须为新路径。组装时沿用原始来源、顺序和每条记录的历史哈希，重建两种提示的完整导出、纯官方对照、拒答回执及终审锁。任何一条重放失败都会阻止组装。查看 `retention.json` 的 `refresh.by_dataset` 获取实际转换数和操作分布。完成后保持新的 `BILAYER_STAGE_DIR`，从下节设置 `BILAYER_PACKAGE_DIR` 的命令开始打包。

### 从已终审的含拒答版扩展 GRPO 并交付

原对齐版 CRON 保留 Temp-R1 实际抽到的 1,069 道合规题。此次交付保留这些题，并从物理 train 中扩展到 14,838 道。下列命令只在尚未建立扩容题池时执行一次，使用全新目录，保留原对照版本。

```bash
python -B -m bi_layer_agent.zero_leakage_audit --expand-grpo-from "$BILAYER_RUNS/stage1" \
    --root "$BILAYER_RUNS/stage1/rl_expanded"
export BILAYER_STAGE_DIR="$BILAYER_RUNS/stage1/rl_expanded"
export BILAYER_PACKAGE_DIR="$PWD/outputs/b200"
export BILAYER_RL_REFUSAL_DIR="$BILAYER_STAGE_DIR/rl_refusal"
# 已完成含拒答 SFT 终审后，首次建立独立 RL 候选。也可将上面的路径指向既有候选目录。
if [[ ! -d "$BILAYER_RL_REFUSAL_DIR" ]]; then
    python -B -m bi_layer_agent.rl_refusal --root "$BILAYER_STAGE_DIR" --folder "$BILAYER_RL_REFUSAL_DIR" --build
fi
python -B -m bi_layer_agent.rl_refusal --root "$BILAYER_STAGE_DIR" --folder "$BILAYER_RL_REFUSAL_DIR"
bash b200/pack.sh
```

已有扩容题池时从设置 `BILAYER_STAGE_DIR` 开始。完整包包含冻结的题表、测试清单和图谱。具体参数、检查点及交付清单见 [B200 运行说明](b200/README.md)。

## 本地检查与分发

```bash
# 无需模型与数据的图环境测试
python -B -m unittest tests.test_graph tests.test_environment -v
# 全套测试需要上文的外部数据、历史测试清单、verl 与本地分词器
python -B -m unittest discover -s tests -t . -v
# 扫描已暂存文件，核对敏感信息、文件类型与 50 MB 上限
python -B -m scripts.check_release --index
```

完整测试会从 `BILAYER_MODEL` 读取 Qwen 分词器，并检查同级的 Qwen3-8B。可将 `BILAYER_EXTRA_TOKENIZER` 指向另一个本地分词器。测试使用模拟教师，不发实际生成请求。

迁移包包含实验数据、图谱、检索器及部分外部依赖。请先确认访问与再分发权限。建议使用受限文件传输、私有对象存储，或在所有仓库读者均获授权的条件下使用[私有仓库的 Release 附件](https://docs.github.com/en/repositories/releasing-projects-on-github/about-releases)。此处的完整迁移包包含更多原始数据和运行依赖，应与本页的两份学生对话分开管理。
