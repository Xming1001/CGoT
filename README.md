# BiLayer-R1

用双层证据图回答时序知识图谱问题。模型把问题拆成查询边，向图谱检索事实，绑定证据并修正查询，再根据时间关系给出答案。结构层保留实体和关系，时间线层记录同一事实的多段时间、交集、间隔与顺序。

![双层证据图及 SFT、GRPO 训练流程](docs/bi_layer_agent_overview.jpg)

[架构与协议](DESIGN.md) · [B200 运行说明](b200/README.md) · [分桶留存](reports/RETENTION.md) · [审计摘要](reports/zero_leakage_audit.json)

## 已发布的 SFT 数据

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

## 目录

| 路径 | 用途 |
|---|---|
| `sft/with_no_answer/` | 正式含拒答版训练对话，标准版与精简版各一份 |
| `bi_layer_agent/` | 时间表示、图更新、检索、环境、奖励、采样、审计、训练和评测 |
| `bi_layer_agent/PROMPT_BILAYER_AGENT.md` | 原始规约及标准学生提示词，程序逐字读取第 3 节 |
| `bi_layer_agent/preflight.json` | 去除原始样例的格式校准及预检摘要 |
| `tests/` | 图、环境、采样、来源、基座兼容和双口径评测测试 |
| `scripts/` | 原题池对齐和发布前检查 |
| `slurm/` | 合成、失败题补采、独立重放、增量扩容与导出模板 |
| `b200/` | 打包、校验、全参训练和评测入口 |
| `reports/` | 聚合统计。真实审计锁随相应私有数据生成 |

## 安装

以下命令均从仓库根目录执行。建议使用 Python 3.10 或 3.11。先安装与目标 GPU 和驱动匹配的 PyTorch，B200 的安装示例见[部署文档](b200/README.md)。完整训练依赖与本实验一致的 Temp-R1 复现工程，其中包含 `verl` 和用于重建原题池的 `search_r1`。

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

可选的 ICEWS 外域评测从 `data/TimelineKGQA/icews-actor-official-*/` 读取 `unified_kg_icews_actor.csv`、`unified_kg_icews_actor_questions_all.json` 和 `test_icews_actor_questions.json`。只装 MultiTQ 和 CRON 时按数据集分别执行预检。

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
| `BILAYER_TEST_MASKS` | 历史重题清单目录，默认为 `$BILAYER_RUNS/tempr1_clean/test` |
| `BILAYER_MODEL`、`BILAYER_E5` | 采样计长的学生分词器所在目录及 E5 本地权重目录。模型推理也支持 `--model` 和 `--e5` |
| `PYTHON_BIN`、`BILAYER_WORKERS`、`BILAYER_RETRIEVER_DEVICE` | 作业 Python 解释器、并发量与 E5 建索引设备，查询留在 CPU |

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

专用 CRON train 没有原生 No Answer。以下流程从物理 train 父记录构造独立题单。先完成上面的纯官方版，随后逐行等待作业成功。独立版的输入、请求与重放放在 `stage1/derived/`，GRPO 不使用派生题。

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

## 在 B200 上执行 SFT、GRPO 和评测

仅把迁移包和同名 SHA-256 校验文件通过授权渠道传到目标机。基础模型权重由目标机提供。下面使用本仓库脚本生成的含拒答版，纯官方包改用 `bilayer_b200.official.tar.gz`。每个包单独解压到空目录。

```bash
ARCHIVE=bilayer_b200.tar.gz
sha256sum --check "$ARCHIVE.sha256"
tar -xzf "$ARCHIVE"
cd bilayer_b200
BASE="$MODEL_DIR"
RUN="$PWD/checkpoints/experiment"
bash b200/run.sh check "$BASE"
bash b200/run.sh sft "$BASE" cron "$RUN/sft"
for d in multitq cron; do
    bash b200/run.sh grpo "$RUN/sft" "$d" "$RUN/grpo-$d"
    bash b200/run.sh dev "$RUN/grpo-$d" "$d" "$RUN/dev-$d"
done
# 在 Dev600 完成选模后，对选中的检查点各执行一次测试
for d in multitq cron; do
    bash b200/run.sh test "$RUN/grpo-$d" "$d" "$RUN/test-$d"
done
```

`MODEL_DIR` 指向本地完整基座。默认全参数 BF16，GRPO 组大小 8，最多 10 轮。SFT 的第三个参数不筛选训练语料。纯官方对照使用 `SFT_SOURCE=official`，精简提示词用 `PROMPT_VARIANT=compact`。Test 复用同一批模型输出，同时报告完整可计分集合和剔除旧重题后的 Clean Test。参见 [B200 文档](b200/README.md)。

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
