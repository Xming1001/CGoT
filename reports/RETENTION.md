# Stage 1 留存统计

正式版共 1,756 条，含 1,685 条纯官方训练轨迹与 71 条 CRON 派生拒答。拒答占总数 4.04%，占 CRON 7.47%。

## 纯官方训练题

每个训练题只计一次。补采列只统计新增成功轨迹，纠错比例仅供监控。
图变化按环境的 corrected 标记统计，包含绑定证据时自动对齐关系或方向。显式改图按模型在 evolve 中发出非绑定编辑的轨迹数统计，两个指标可能重叠。
来源隔离指缺少官方 train 物理来源的原候选题，不计入留存率分母。

| 数据集与题型 | 独立 train | 首轮 | 补采新增 | 合格保留 | 留存率 | 图变化 | 显式改图 | No Answer | 来源隔离 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| cron/complex/object | 45 | 15 | 16 | 31 | 68.9% | 0 | 0 | 0 | 0 |
| cron/complex/relation_duration | 63 | 30 | 17 | 47 | 74.6% | 3 | 0 | 0 | 0 |
| cron/complex/relation_ranking | 122 | 119 | 1 | 120 | 98.4% | 7 | 1 | 0 | 0 |
| cron/complex/relation_union_or_intersection | 0 | 0 | 0 | 0 | — | 0 | 0 | 0 | 28 |
| cron/complex/subject | 45 | 8 | 6 | 14 | 31.1% | 12 | 11 | 0 | 0 |
| cron/medium/object | 45 | 17 | 7 | 24 | 53.3% | 2 | 1 | 0 | 0 |
| cron/medium/relation_duration | 67 | 51 | 10 | 61 | 91.0% | 10 | 2 | 0 | 0 |
| cron/medium/relation_union_or_intersection | 49 | 42 | 1 | 43 | 87.8% | 2 | 0 | 0 | 51 |
| cron/medium/subject | 45 | 12 | 1 | 13 | 28.9% | 4 | 2 | 0 | 0 |
| cron/simple/duration | 142 | 121 | 5 | 126 | 88.7% | 17 | 3 | 0 | 0 |
| cron/simple/object | 42 | 33 | 5 | 38 | 90.5% | 6 | 1 | 0 | 0 |
| cron/simple/subject | 39 | 14 | 8 | 22 | 56.4% | 4 | 2 | 0 | 0 |
| cron/simple/timestamp_end | 117 | 108 | 2 | 110 | 94.0% | 3 | 0 | 0 | 0 |
| cron/simple/timestamp_range | 146 | 124 | 6 | 130 | 89.0% | 13 | 1 | 0 | 0 |
| cron/simple/timestamp_start | 108 | 101 | 0 | 101 | 93.5% | 7 | 1 | 0 | 0 |
| multitq/Multiple/after_first | 171 | 148 | 0 | 148 | 86.5% | 148 | 140 | 0 | 0 |
| multitq/Multiple/before_last | 189 | 149 | 0 | 149 | 78.8% | 149 | 140 | 0 | 0 |
| multitq/Multiple/equal_multi | 243 | 116 | 0 | 116 | 47.7% | 116 | 46 | 0 | 0 |
| multitq/Single/before_after | 201 | 98 | 0 | 98 | 48.8% | 98 | 29 | 0 | 0 |
| multitq/Single/equal | 180 | 172 | 0 | 172 | 95.6% | 172 | 18 | 0 | 0 |
| multitq/Single/first_last | 127 | 122 | 0 | 122 | 96.1% | 122 | 12 | 0 | 0 |
| 合计 | 2186 | 1600 | 85 | 1685 | 77.1% | 895 | 410 | 0 | 79 |

## 显式改图操作次数

| 操作 | 次数 |
|---|---:|
| `drop_edge` | 22 |
| `prune_entities` | 11 |
| `revise_edge` | 438 |
| `update_constraint` | 7 |

## MultiTQ 增量与第一版对照

原有 631 道候选题全部跳过。新增合格数以独立重放后正式导出为准。

| 题型 | 原候选 | 新增候选 | 现候选 | 原留存 | 新增合格 | 现留存 | 新题通过率 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Multiple/after_first | 91 | 80 | 171 | 80 | 68 | 148 | 85.0% |
| Multiple/before_last | 89 | 100 | 189 | 68 | 81 | 149 | 81.0% |
| Multiple/equal_multi | 93 | 150 | 243 | 53 | 63 | 116 | 42.0% |
| Single/before_after | 51 | 150 | 201 | 29 | 69 | 98 | 46.0% |
| Single/equal | 180 | 0 | 180 | 172 | 0 | 172 | — |
| Single/first_last | 127 | 0 | 127 | 122 | 0 | 122 | — |
| 合计 | 631 | 480 | 1111 | 524 | 281 | 805 | 58.5% |

## CRON 派生拒答

派生题与原生题分开计数。每条均有物理 train 父记录、全图区间证明与独立重放回执。
官方题表中的来源隔离行没有恢复使用。单个 KG 事件可与评估题共享，事件组合和规范化题干均未复用。

| 难度与运算 | 独立候选 | 合格保留 | 留存率 |
|---|---:|---:|---:|
| complex/intersection | 18 | 17 | 94.4% |
| complex/union | 18 | 18 | 100.0% |
| medium/intersection | 18 | 18 | 100.0% |
| medium/union | 18 | 18 | 100.0% |
| 合计 | 72 | 71 | 98.6% |

## 离线重放与符号读出

| 数据集 | 重放通过 | 符号读出 | 文本读出 |
|---|---:|---:|---:|
| multitq | 805 | 742 | 63 |
| cron | 951 | 884 | 67 |

每条轨迹均从原动作重新执行。旧观察不进入新环境。仅在绑定证据给出等价结果时改写终态。标准与精简版共享同一批题目。

共 1,626 条轨迹采用符号读出。CRON 的 71 条派生拒答全部通过原事件与区间证明核对，其中 35 条使用 `intersection`，36 条使用 `union`。455 条 `project` 中有 450 条使用 `var`，另外 5 条保留按列投影。MultiTQ 的 339 条投影全部使用变量。
