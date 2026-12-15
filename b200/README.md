# BiLayer 跨基座训练包

本包面向单张 B200 的全参数 BF16 训练。基础模型权重由目标机器提供。推荐用单独的工作目录保存每个基座、提示词版本和数据集的检查点，避免覆盖其他实验。包内没有 API 密钥、教师请求账本、失败对话、原 Temp-R1 轨迹或同桶重复采样版题表。

## 迁移和环境

正式版为 `bilayer_b200.tar.gz`，另有纯官方对照版 `bilayer_b200.official.tar.gz`。任选一包，与同名的 `.sha256` 校验文件一起传到目标机。两包都解压为 `bilayer_b200/`，比较时请分别解压到不同的空目录。纯官方版使用下面命令时将 `ARCHIVE` 改成相应文件名。

```bash
ARCHIVE=bilayer_b200.tar.gz
sha256sum --check "$ARCHIVE.sha256"
tar -xzf "$ARCHIVE"
cd bilayer_b200
```

此目录下的脚本适用于从本仓库生成的迁移包。早期迁移包的入口在 `bi_layer_agent/b200/`，以各包内的说明为准。

推荐 Python 3.10 或 3.11 和带原生 Blackwell 支持的 PyTorch。已有可用的 B200 容器可沿用其 PyTorch。新环境可以参考 [PyTorch 的 Blackwell 支持说明](https://pytorch.org/blog/pytorch-2-7/) 和 [PyTorch 安装版本表](https://pytorch.org/get-started/previous-versions/) 选择与驱动匹配的官方构建。以下是新环境示例。

```bash
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r b200/requirements.txt
bash b200/run.sh check
```

`check` 只读校验文件哈希，重新对照官方 train、validation、test 源记录，核对 SFT 和 GRPO 题表、两种提示词、两个评测分母与 8 条轨迹的奖励分组。传入基座目录后还会用该分词器核对动作掩码。开始训练或评测的命令额外检查当前 GPU 能否执行 BF16 矩阵乘法。目标环境仍需自行满足驱动、空间与运行库要求。

## 运行顺序

从包根目录执行。将 BASE 设置为本机完整基座路径，RUN 设置为全新输出目录。四个基座可分别执行相同命令。脚本支持 Qwen3-4B、Qwen3-8B、Qwen2.5-7B 和 Llama-3.1-8B 对应的 ChatML 或 Llama 3 角色模板。

```bash
BASE=/models/Qwen3-4B-Instruct-2507
RUN=/checkpoints/qwen3-4b-standard
ENTRY=b200/run.sh
bash "$ENTRY" check "$BASE"
bash "$ENTRY" sft "$BASE" cron "$RUN/sft"
for TASK in multitq cron; do
    bash "$ENTRY" dev "$RUN/sft" "$TASK" "$RUN/sft-dev-$TASK"
    bash "$ENTRY" grpo "$RUN/sft" "$TASK" "$RUN/grpo-$TASK"
    bash "$ENTRY" dev "$RUN/grpo-$TASK" "$TASK" "$RUN/grpo-dev-$TASK"
done
```

SFT 使用经审计的双语料题集。第三个参数是 GRPO 和评测的语料选择，SFT 不按这个参数筛题。正式包默认读取 `with_no_answer/`，包含全部官方合格样本和通过重放的 CRON 派生拒答。纯官方包默认读取 `strict/`。正式包内可用以下命令直接运行纯官方对照组。

```bash
SFT_SOURCE=official bash "$ENTRY" sft "$BASE" cron "$RUN/sft-official"
```

两组的 GRPO 题池均只包含物理 train 原生题。不要叠加 `strict/`、`with_no_answer/` 或 `derived/`，重叠部分会重复训练。每个检查点的 `bilayer.json` 记录所选训练集目录、哈希和提示词版本。默认 `PROMPT_VARIANT=standard`。用 `PROMPT_VARIANT=compact bash "$ENTRY" sft "$BASE" cron "$RUN/sft-compact"` 单独运行精简提示词对照组。后续 GRPO 和评测自动读取检查点的提示词配置。标准版和精简版覆盖同一批题。

SFT 默认 1 轮，8 次梯度累积。GRPO 默认 300 步，前 40% 从第一阶段 hard 池抽取，后 60% 从第二阶段按 7 比 3 取 hard 和 easy。两阶段题表沿用原实验的课程覆盖，实跑跨阶段按题号去重，不重复抽同一个 prompt。每题在线独立生成 8 条轨迹，最多 10 轮。策略是全参 BF16，KL 参照为冻结的 SFT 权重。使用 FP32 主权重与 AdamW 状态，分块转换梯度。当前更新以单个完整动作及其上下文为单位。可用 `SFT_EPOCHS`、`SFT_LR`、`SFT_ACCUM`、`GRPO_STEPS`、`GRPO_LR`、`DEVICE` 调整参数。步数超出严格题池可抽的独立题数会报错。

Dev600 中每个语料各 300 题，仅用于比较检查点。固定选择后再运行对应数据集的测试命令。示例假设选择了 GRPO 检查点。

```bash
for TASK in multitq cron; do
    bash "$ENTRY" test "$RUN/grpo-$TASK" "$TASK" "$RUN/test-$TASK"
done
```

评测每个可计分问题只推理一次，输出 `predictions.jsonl` 和 `report.json`。查看 `test_views.official`、`test_views.clean` 和 `test_views.historical_overlap`。CRON 在 8,344 行中有 198 行缺少有效标签，官方可计分 8,146 行，剔除 165 个历史重合 ID 后可计分 7,981 行。MultiTQ 官方 54,584 行，剔除旧候选池同文题 1 行后计分 54,583 行。

## 文件与边界

- `bi_layer_agent/runs/stage1/strict/` 包含两个学生 SFT 导出、两个 SFT 来源清单和两阶段 GRPO 清单。每条记录的 `source` 标注官方文件、从 1 开始的数组记录号、原始 ID 及原始记录 SHA-256。
- 正式包另含 `derived/` 和 `with_no_answer/`。前者存放派生题、全图证明、独立审计与拒答回执，训练入口只接受完整题集。后者是纯官方轨迹按原字节顺序拼接合格拒答后的完整导出。拒答记录标为 `source.type=derived_train`，可按 `source.parents` 找到每条官方 train 父记录，按 `proof_sha256` 复核证据。单个 KG 事实与评测题可以共享，官方问题中的事件组合被排除。
- `zero_leakage_audit.json` 中 `final_sft` 只计原生官方题，`combined_sft` 计入派生题。混合版六组来源 ID 交集同时检查派生 ID 和物理父记录 ID。审计只在去重排除和验证阶段读取验证及测试标签，训练更新使用锁定题表。
- `zero_leakage_audit.json` 和 `replay_receipts.jsonl` 分别记录物理交集与通过重放的动作摘要哈希。迁移时可核对源数据和对话一致性。两份学生格式都没有分词器 ID，只有 assistant 动作参与监督，消息模板、系统、问题和环境反馈均屏蔽。
- `RETENTION.md` 与 `retention.json` 记录首轮、差量、最终留存及纠错统计。`excluded_nonphysical.jsonl` 只记录隔离记录的 ID 和原因，不可用于训练。
- `Temp-R1-vllm085/data` 下的官方文件用于重新审计、验证和评测。训练入口拒绝任何未列入最终审计的清单。原始 `events` 等字段不会进入模型消息。
- `Temp-R1-vllm085/corpus` 是两个图谱，`models/e5-base-v2` 是检索器。GPU 只参与词表建索引，实时 E5 查询及 FAISS 检索留在 CPU。
- `Temp-R1-vllm085/verl` 只包含本地用到的损失计算及其导入依赖。无需另行安装其他版本的 verl。目录外部的基础模型不在校验清单中。
