# BiLayer-R1 · B200 训练与评测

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

原始时间标签保留在证据和状态中。计分只在完整区间对中，将左侧的 `beginning of time`、右侧的 `end of time` 与相应边界时间戳视为等价，单端点保持原有口径。可修正错误会收到 `<error>`，每题最多两次，每次占用一轮。最终答案完全正确且通过溯源时，v4 免扣纠错分，v5 每次扣 0.02。其余非致命情况下每次扣 0.03。详细操作见包根目录的 `DESIGN.md`。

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

## 训练参数和资源

- 本版默认使用全参数 BF16，优化器维护 FP32 主权重。SFT 默认 1 轮，8 次梯度累积。每轮只监督 assistant 的思考摘要和动作，系统提示、用户问题、图状态与证据均被掩码。
- GRPO 策略全参更新，计算 KL 使用冻结的同源 SFT 参考模型。每题 8 条轨迹，每条默认最多 12 轮。默认每步 16 题、共 500 步，每 100 步保存完整权重。
- 本版候选题池为 MultiTQ 385,292 道、CRON 14,838 道，每套默认各抽 8,000 道。旧版未扩容的 CRON 题表容量不足，需使用新版完整包。在线轨迹量为计划值，训练结束后可从各自的 `training.jsonl` 统计实际更新。
- 每个语料保留一份 SFT 和两路 GRPO 检查点。默认 `DEVICE=cuda:0`，使用作业分配的可见设备编号。E5 在该设备上编码查询，FAISS 在 CPU 检索。

## 对照实验和常见问题

| 需求 | 做法 |
|---|---|
| 全程只用官方训练题 | 设置 `SFT_SOURCE=official GRPO_SOURCE=official`，SFT 为 MultiTQ 805 条、CRON 880 条 |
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
export BILAYER_RL_REFUSAL_DIR="$BILAYER_STAGE_DIR/rl_refusal"
# 已完成含拒答 SFT 终审后，首次建立独立 RL 候选。也可将上面的路径指向既有候选目录。
if [[ ! -d "$BILAYER_RL_REFUSAL_DIR" ]]; then
    python -B -m bi_layer_agent.rl_refusal --root "$BILAYER_STAGE_DIR" --folder "$BILAYER_RL_REFUSAL_DIR" --build
fi
python -B -m bi_layer_agent.rl_refusal --root "$BILAYER_STAGE_DIR" --folder "$BILAYER_RL_REFUSAL_DIR"
bash b200/pack.sh
```

`BILAYER_STAGE_DIR` 应指向直接包含 `strict/` 和 `zero_leakage_audit.json` 的目录。省略时使用 `$BILAYER_RUNS/stage1`。需要一个 `data/TimelineKGQA/icews-actor-official-*/` 子目录，内含上表的测试题和图谱。打包器逐文件写入 `SHA256SUMS`，输出正式包、同名 `.sha256` 和 `B200_FILES.json`。只含纯官方 SFT 的独立包使用 `bilayer_b200.official.tar.gz` 文件名。

解压后的 `b200/run.sh` 从包内读取数据和 E5，忽略源机器的路径覆盖。完整迁移包包含原始数据及第三方权重，请通过获授权的私有渠道分发。
