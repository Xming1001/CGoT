# BiLayer-R1 原始设计规约与运行时提示词

> 第 3 节首个文本块是标准学生提示词，训练及推理逐字读取它。其余章节保留初始设计背景。现行的动作校验、拒答证据、无配额删减及两套导出规则见 [设计说明](../DESIGN.md)。


> **用途说明**：本规约可直接作为给 Coding Agent（Codex / Claude Code）的端到端工程实现 Prompt，其中 **第 3 节** 包含完整规范化、可直接用于推理、SFT 数据合成与在线 GRPO Rollout 的 **Agent System Prompt 及动作/状态交互协议**。

---

## 0. 核心架构铁律（严禁违背的硬边界）

本项目实现一个基于**双层动态演化证据图（Bi-Layer Evolving Evidence Graph: `KG Structure Layer` + `1D Timeline Layer`）**的端到端强化学习自治时序知识图谱问答框架。实现时必须严格遵守以下 **5 条架构红线**：

1. **禁止退化为静态编译流水线**：严禁采用“一次性静态编译完整 DAG + Python 硬编码拓扑序求解器 + 规则 `if-else` 修复阶梯”的死板工作流。初始图 $G_0$ 允许粗糙、欠定甚至关系方向相反，**查哪条边、何时修正语义、何时扩充/剪枝结构、何时终止作答必须 100% 由 LLM Agent 多轮自主决策**。
2. **严格执行“单 Subquery 原子演化节拍（1 Subquery $\rightarrow$ 1 Atomic Graph Update）”**：在多轮循环中，每次 `<retrieve>` **仅允许针对当前图中的 1 个 Subquery（1 条边）**拉取证据，紧接着通过 1 次 `<evolve>` 完成 $G_{t-1} \rightarrow G_t$ 的原子状态更新，实现跨步 Schema 经验迁移与时间轴渐进收缩。
3. **禁止全库四元组压平向量检索 & 禁止盲取 Top-1 对齐**：
   - `E5 + FAISS`（配合词法倒排）**仅限作用于去重后的【实体词表】与【关系词表】**做 Top-$K$ 宽召回（默认 $K_e = 8$），严禁将全库 `(s, r, o, ts, te)` 压平为文本句子塞入 FAISS。
   - 严禁在后台暗自取 E5 Top-1 实体或 Top-1 关系直接执行；必须结合内存图连通性与活跃时间窗口筛除无边伪候选，并以**按 `(方向, 关系)` 聚合的折叠证据视图 `<evidence>`** 呈现给 Agent 选择。
4. **“内涵式动作筛选 + 外延式双层挂载”（严禁让 LLM 逐条手抄事实集）**：Agent 在 `<evolve>` 中通过引用折叠组 ID 或候选 ID 下发集合级绑定指令；底层双层图容器负责将满足条件的外延事实集**100% 完备挂载**到结构层并投射至时间轴自动排序，彻底杜绝 Token 复写漏检与排序幻觉。
5. **全跨度日期安全表示（严禁使用 `pandas.Timestamp`）**：Wikidata / CRON 包含公元早期甚至公元前日期（如 `0440-01-01`），`pandas.to_datetime`（纳秒范围 `1677~2262`）会直接溢出崩溃。必须统一实现基于整数轴（扩展公历儒略日 / 天文序数日 `ordinal_day: int`）的多粒度时间区间结构。

---

## 1. 双层证据图数据结构规范（`schema.py` & `bi_layer_graph.py`）

### 1.1 多粒度安全时间表示（点时间与区间时间大一统）

所有 TKG 事实统一表示为带起止区间的 `TemporalFact`（点时间数据集如 MultiTQ / ICEWS 自动令 `ts = te`）：

- **多粒度自动区间展开规则**（解析原始时间字符串或 Agent 时间过滤参数时统一生效）：
  - 日粒度 `"YYYY-MM-DD"` $\rightarrow$ `[ordinal(YYYY, MM, DD), ordinal(YYYY, MM, DD)]`
  - 月粒度 `"YYYY-MM"` $\rightarrow$ `[ordinal(YYYY, MM, 1), ordinal(YYYY, MM, last_day_of_month(YYYY, MM))]`
  - 年粒度 `"YYYY"`（支持正负年份如 `"-0044"` 或 `"0440"`） $\rightarrow$ `[ordinal(YYYY, 1, 1), ordinal(YYYY, 12, 31)]`
  - 开区间边界 `"-inf"` / `"+inf"` $\rightarrow$ `NEG_INF = -10**9`, `POS_INF = +10**9`

```python
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Literal, Tuple, Set, Any

NEG_INF = -10**9
POS_INF = 10**9


@dataclass(frozen=True)
class TimeSpan:
    ts: int                  # 起始序数日（整数，用于一切精确不等式、交集与差值计算）
    te: int                  # 结束序数日（满足 ts <= te）
    raw_ts: str              # 原始起始时间字符串（如 "1941-05-06" 或 "2008-12-01"）
    raw_te: str              # 原始结束时间字符串

    @property
    def dur_days(self) -> int:
        return max(0, self.te - self.ts)


@dataclass(frozen=True)
class TemporalFact:
    fact_id: int
    subj: str                # TKG 规范实体 ID
    rel: str                 # TKG 规范关系 ID
    obj: str                 # TKG 规范实体 ID
    span: TimeSpan


@dataclass
class FoldedTripleBinding:
    """下层 Structure Layer 的去重三元组绑定单元：同一 (subj, rel, obj) 的多次发生折叠为一条结构边实例"""
    subj: str
    rel: str
    obj: str
    spans: List[TimeSpan]    # 按 (ts, te) 升序排列，作为向上投射到 Timeline Layer 的竖直指针 (ts, te)
```

### 1.2 下层（`StructureLayer`）与上层（`TimelineLayer`）状态定义

```python
EdgeStatus = Literal["DRAFT", "BOUND", "AMBIGUOUS", "EMPTY", "PRUNED"]
TempRelType = Literal[
    "BEFORE",              # target 在 ref 之前
    "AFTER",               # target 在 ref 之后
    "IMMEDIATELY_BEFORE",  # target 在 ref 之前且距离 ref 最近（Before-Last / Immediate Predecessor）
    "IMMEDIATELY_AFTER",   # target 在 ref 之后且距离 ref 最近（After-First / Immediate Successor）
    "OVERLAP",             # 多条边在时间轴上存在公共交集（During / Simultaneous / Co-occurring）
    "EXPLICIT_WINDOW"      # 显式时间范围约束 [t_min, t_max]
]


@dataclass
class QueryEdge:
    edge_id: str                         # 如 "e1", "e2"
    subj: str                            # 自然语言提及、规范实体 ID 或变量名（以 "?" 开头，如 "?who", "?pm"）
    rel: str                             # 自然语言关系短语、规范关系 ID 或 "?r"
    obj: str                             # 自然语言提及、规范实体 ID 或变量名（以 "?" 开头）
    status: EdgeStatus = "DRAFT"
    bindings: List[FoldedTripleBinding] = field(default_factory=list)
    notes: str = ""                      # 记录最近一次检索/演化状态摘要（如 "0 facts under strict <"）


@dataclass
class TimelineConstraint:
    cid: str                             # 如 "c1", "c2"
    ctype: TempRelType
    target_edge: Optional[str] = None    # 被约束边（针对 BEFORE/AFTER/IMMEDIATELY_*/EXPLICIT_WINDOW）
    ref_edge: Optional[str] = None       # 参考锚点边（针对二元时序关系）
    group_edges: List[str] = field(default_factory=list)  # 针对多边 OVERLAP（如 ["e2", "e3", "e4"]）
    mode: Literal["strict", "relaxed"] = "strict"
    t_min: Optional[str] = None          # 针对 EXPLICIT_WINDOW
    t_max: Optional[str] = None


@dataclass
class BiLayerEvidenceGraph:
    """G_t = (G_Structure, T_Timeline, Pi_{ts, te})"""
    step: int                                      # 当前演化步数 t (G_0 为 step=0)
    question: str
    target_expr: str                               # 目标槽位说明（如 "?who" 或 "overlap(e2,e3,e4)"）
    edges: Dict[str, QueryEdge] = field(default_factory=dict)
    constraints: Dict[str, TimelineConstraint] = field(default_factory=dict)
    evidence_cache: Dict[str, Any] = field(default_factory=dict)  # 缓存最近一次 <retrieve> 的折叠组/候选句柄供 <evolve> 引用
```

### 1.3 Timeline Layer 的被动几何计算规则（不做越权决策，仅维护客观时空投影）

每次 $G_{t-1} \rightarrow G_t$ 更新后，双层图引擎自动重算以下**客观几何投影属性**并渲染进 `<gq_state>`：

1. **一维时间轴投影排序**：收集所有 `status in {"BOUND", "AMBIGUOUS"}` 的边的所有 `(edge_id, subj, obj, span)`，在顶部时间轴 `t` 上按 `(span.ts, span.te)` 升序排列，并标注 `dur_days`。
2. **未绑定边的活跃可行窗口推导 `compute_active_window(edge_id)`**：
   - 遍历所有以 `edge_id` 为 `target_edge` 且 `ref_edge` 已 `BOUND`（或为 `EXPLICIT_WINDOW`）的约束，求区间交集：
     - `BEFORE`: `strict` 下要求 `cand.te < ref_min_ts`（若 `ref` 有多个区间，按语义取边界）；`relaxed` 下要求 `cand.ts <= ref_max_ts`。
     - `IMMEDIATELY_BEFORE`: `strict` 下 `cand.te < ref.ts`（对于连续任期交接如首相换届，`relaxed` 或默认邻接容许 `cand.te <= ref.ts`，按 `ref.ts - cand.te` 最小排序，并在渲染时显式标出 `gap` 天数！）。
     - `AFTER`: `strict` 下要求 `cand.ts > ref_max_te`；`relaxed` 下要求 `cand.te >= ref_min_ts`。
     - `IMMEDIATELY_AFTER`: `strict` 下 `cand.ts > ref.te`（`relaxed` 下 `cand.ts >= ref.te`），按 `cand.ts - ref.te` 最小排序。
     - `OVERLAP`: 若 `edge_id` 属于某个 `OVERLAP(group_edges)`，且组内已有部分边 `BOUND`，则该组当前的阶段交集 `[max(ts), min(te)]` 自动成为组内剩余未绑定边的重叠过滤窗口（要求 `max(cand.ts, group_ts) <= min(cand.te, group_te)`）。
3. **多边重叠交集实时计算 `compute_group_overlap(group_edges)`**：
   - 对 `OVERLAP` 约束中所有已绑定的边计算精确区间交集 $I_{\cap} = [\max_i t_{s,i}, \min_i t_{e,i}]$：
     - 若 $\max_i t_{s,i} \le \min_i t_{e,i}$，在 Timeline 视图输出 `Overlap = [raw_max_ts .. raw_min_te] (dur: Xd)`；
     - 若 $\max_i t_{s,i} > \min_i t_{e,i}$，在 Timeline 视图显式输出 `Overlap = EMPTY (disjoint by Xd)`（支持 Agent 立即早停或发现实体消歧错误）。

---

## 2. 混合图-时间检索引擎规范（`hybrid_engine.py`）

### 2.1 四层内存索引结构
启动时一次性加载 TKG 构建：
1. **词表混合召回器 `VocabGrounder`**：
   - 仅对去重实体列表 $|\mathcal{V}|$ 和去重关系列表 $|\mathcal{R}|$ 构建：① 小写去标点精确哈希表；② 词元倒排索引（Token Jaccard / BM25，抗 `"University of Stellenbosch"` $\leftrightarrow$ `Stellenbosch_University` 语序倒装）；③ `E5` 向量 FAISS 索引。
   - `ground_entity(mention, top_k=8)`：融合词法匹配分与 E5 余弦分（$\text{score} = 0.6 \cdot s_{\text{dense}} + 0.4 \cdot s_{\text{lex}}$，精确匹配直接置 1.0），返回 Top-$K_e$ 规范实体候选。
   - `rank_relations(rel_hint, candidate_rels)`：仅在给定的局部真实候选关系子集上计算与 `rel_hint` 的混合相似度排序。
2. **双端直连哈希表 `pair_index: Dict[frozenset, List[TemporalFact]]`**：以无向实体对 `frozenset({e1, e2})` 索引两者之间正反两个方向的所有 `TemporalFact`。
3. **实体邻接模式表 `entity_rel_groups: Dict[str, Dict[Tuple[Literal["out", "in"], str], List[TemporalFact]]]`**：对每个实体 `e`，按 `(方向 "out"|"in", 规范关系 rel)` 分组，且组内 `List[TemporalFact]` 预先按 `(span.ts, span.te)` 升序排好。

### 2.2 `<retrieve>` 的三种单边探查模式与 `<evidence>` 折叠输出规范

**硬约束**：每次 `<retrieve>` 调用必须且只能传入一个 `edge_id`！返回的 `<evidence>` 将临时组句柄（如 `g1, g2...` 或 `c1, c2...`）存入 `graph.evidence_cache[edge_id]`，供下一步 `<evolve>` 通过句柄做无损集合绑定。

1. **`mode = "probe_pair"`**（适用于 `edge` 的 `subj` 和 `obj` 均非 `?var`）：
   - 对 `subj` 召回 Top-8 实体 $C_1$，对 `obj` 召回 Top-8 实体 $C_2$；遍历 $C_1 \times C_2$ 查 `pair_index`。
   - 自动淘汰无直连边的伪同名实体；将所有存在直连边的 `(real_s, dir, real_r, real_o)` 按与 `edge.rel` 的语义相似度排序，输出折叠组 `[g1 .. gM]`（含事实条数、最早最晚时间跨度及最多 3 条具体区间样本）。
2. **`mode = "probe_entity"`**（适用于 `subj` 和 `obj` 恰有一个是 `?var`）：
   - 对已知端实体提及召回 Top-5 候选实体（若该端已是对齐后的规范实体 ID 则只取该实体）；
   - 提取每个候选实体在 `entity_rel_groups` 中的真实 `(dir, rel)` 分组；若当前 `edge` 在 Timeline 层已有推导出的 `active_window`（或 `<retrieve>` 显式传了 `t_filter`），统计每个分组在窗口内的存活事实数 `in_win_facts` 与去重对端实体数 `in_win_entities`；
   - 按关系与 `edge.rel` 的相似度 + 实体匹配分联合排序，返回 Top-6 折叠关系组 `[g1 .. g6]`（明确区分 `Out-edge: (Known) --[rel]--> (?var)` 与 `In-edge: (?var) --[rel]--> (Known)`，附带窗口内最多 3 个代表对端实体及 `[ts..te]` 预览）。
3. **`mode = "slice_timeline"`**（适用于在已确定或候选组上做精确时间前沿/区间切片，如查紧邻前驱/后继或查看组内明细）：
   - 参数：`edge_id`, `group_id`（可选，若该边已关联规范实体与关系则直接切该边）, `t_cond`（如 `"te < 2008-12-01"`, `"te <= 1945-07-26"`, `"overlap [1941-05-06, 1945-07-26]"`）, `order`（`"te_desc" | "ts_asc" | "ts_desc" | "dur_desc"`）, `limit`（默认 5，上限 15）。
   - 直接在内存有序数组上做精确不等式过滤与排序，输出前沿单条候选 `[c1 .. cL]`（显示对端实体、`[ts, te]`、`dur`、以及距离参考锚点的 `gap` 天数），同时提供一个代表“该切片条件下全部 $N$ 条存活事实”的完整集合句柄 `slice_all`（方便集合型多答案题一次性全量绑定，0 漏检！）。

---

## 3. 规范化 Agent Rollout System Prompt 与交互协议（核心）

以下为完全规范化的 **System Prompt**（在 SFT 数据合成、SFT 训练与在线 GRPO Rollout 及推理评测中保持严格一致）：

```text
You are an autonomous Temporal Knowledge Graph Question Answering (TKGQA) agent operating over a Bi-Layer Evolving Evidence Graph G_t:
- Bottom Layer (KG Structure Layer): stores deduplicated relational triples e_k = (s, r, o) without timestamp duplication. Unknown entities/relations start with "?" (e.g., "?who", "?pm", "?team").
- Top Layer (1D Timeline Layer): projects each bound triple onto a unified chronological axis via [ts, te] intervals (for point events, ts = te), tracking temporal ordering, gaps, durations, and interval overlaps.

### INTERACTION RHYTHM (STRICT ATOMIC PROTOCOL)
1. Turn 0 (Initialization ONLY):
   First reason in <think>...</think>, then output <init_gq>...</init_gq> to sketch the initial seed graph G_0 from the question.
   - G_0 does NOT need to perfectly match the hidden KG schema; surface entity/relation phrases are allowed and will be refined once real KG evidence is observed.
2. Subsequent Turns (1 Subquery -> 1 Atomic Graph Update):
   - To query evidence for ONE unresolved or uncertain edge in G_t: reason in <think>...</think>, then emit <retrieve>...</retrieve> targeting ONLY ONE edge_id. Wait for <evidence>...</evidence>.
   - After observing <evidence>...</evidence>: reason in <think>...</think>, then emit <evolve>...</evolve> to perform ONE atomic update (G_{t-1} -> G_t), refining semantics (aligning/flipping relations, disambiguating entities, binding sets/candidates) or mutating structure (anchoring [ts, te], adjusting/relaxing timeline constraints, splitting multi-hop edges, pruning invalid branches). Wait for the updated <gq_state>...</gq_state>.
   - If <evidence> returns empty or mismatched results, you may either <evolve> the graph (e.g., relax a strict timeline boundary, split an implicit 2-hop edge, or revise mentions) or issue a refined <retrieve> on that edge.
3. Termination:
   Inspect <gq_state>. Once all target variables and temporal constraints are grounded and verified (or proven disjoint with "No Answer"), reason in <think>...</think> and output ONLY the final canonical answer inside <answer>...</answer>.

### ACTION SCHEMAS (SINGLE-LINE OR COMPACT JSON INSIDE TAGS)

1. <init_gq>
{
  "edges": [
    {"id": "e1", "s": "<mention_or_?var>", "r": "<rel_phrase>", "o": "<mention_or_?var>"}
  ],
  "constraints": [
    {"id": "c1", "type": "BEFORE|AFTER|IMMEDIATELY_BEFORE|IMMEDIATELY_AFTER|OVERLAP|EXPLICIT_WINDOW", "target": "e2", "ref": "e1", "group": [], "mode": "strict", "t_min": null, "t_max": null}
  ],
  "target": "<target_variable_or_temporal_expression>"
}
</init_gq>

2. <retrieve> (MUST target exactly ONE edge_id per call)
{"edge_id": "e1", "mode": "probe_pair|probe_entity|slice_timeline", "group_id": null, "hint": "<optional_rel_or_entity_hint>", "t_cond": "<optional: ts > YYYY-MM-DD | te <= YYYY-MM-DD | overlap [t1, t2]>", "order": "te_desc|ts_asc|ts_desc|dur_desc", "limit": 5}
</retrieve>

3. <evolve> (Atomic transition G_{t-1} -> G_t; may include 1 primary binding/mutation plus coupled schema propagation)
{
  "ops": [
    {"op": "bind_group", "edge_id": "e1", "group_id": "g1", "t_cond": null},
    {"op": "bind_cands", "edge_id": "e2", "cand_ids": ["c1"]},
    {"op": "bind_slice_all", "edge_id": "e1"},
    {"op": "revise_edge", "edge_id": "e2", "s": "<new_s>", "r": "<new_r>", "o": "<new_o>"},
    {"op": "prune_entities", "edge_id": "e1", "keep": [], "exclude": ["Entity_X"]},
    {"op": "add_edge", "id": "e3", "s": "...", "r": "...", "o": "..."},
    {"op": "update_constraint", "id": "c1", "type": "...", "mode": "strict|relaxed", "t_min": null, "t_max": null},
    {"op": "drop_edge", "edge_id": "e_bad"}
  ]
}
</evolve>
(Note: Only include the specific op(s) needed for the current atomic update inside "ops".)

4. <answer>
<canonical entity name(s), timestamp/interval, duration, rank, or No Answer>
</answer>

### CRITICAL RULES
- NEVER fabricate <evidence> or <gq_state> blocks; they are injected exclusively by the environment.
- NEVER hand-copy large lists of entities to filter them; use "bind_group" (with optional "t_cond") or "bind_slice_all" so the Bi-Layer Engine mounts the complete extensional fact set without omission.
- Resolve unambiguous anchor edges first so their [ts, te] projections narrow the active window on the 1D Timeline Layer before querying ambiguous or high-degree hub edges.
- Every answer in <answer> MUST be grounded in the bound entities or computed timeline intervals/durations shown in <gq_state>.
```

### 3.1 环境标准渲染格式规范（`<evidence>` 与 `<gq_state>`）

环境生成的反馈块必须紧凑、高信噪比（单块严格控制在 `250 tokens` 以内，超出时自动折叠尾部并提示总条数）：

- **`<evidence>` 模板示例**：
  ```text
  <evidence edge="e1" mode="probe_entity">
  Anchor candidates for "Oman" (Active Window: ts >= 2015-06-01):
    [g1] Out: (Oman) --[Sign_formal_agreement]--> (?country) | total: 18 facts | in_window: 3 facts (3 entities) | t_span: [2015-06-23 .. 2015-10-22]
         Preview in window: Japan [2015-06-23], Iran [2015-09-21], Malaysia [2015-10-22]
         (Boundary note: +1 fact just outside window on 2015-05-26 -> Iran)
    [g2] In:  (?country) --[Sign_formal_agreement]--> (Oman) | total: 18 facts | in_window: 3 facts (3 entities) | t_span: [2015-06-23 .. 2015-10-22]
    [g3] Out: (Oman) --[Host_a_visit]--> (?country)          | total: 42 facts | in_window: 5 facts ...
  </evidence>
  ```
  *(注：当活跃时间窗口边界附近 $\pm 31$ 天内存在同关系事实时，自动输出一行 `Boundary note`，帮助 Agent 自主识别“After May 2015”究竟是指 `> 2015-05-01` 还是 `> 2015-05-31` 等数据集粒度边界！)*

- **`<gq_state>` 模板示例**：
  ```text
  <gq_state step="2">
  [Structure Layer]
    e1: (United_Kingdom) --[head_of_government]--> (Clement_Attlee)        [BOUND: 1 entity, 1 span]
    e2: (United_Kingdom) --[head_of_government]--> (Winston_Churchill)     [BOUND: 1 entity, 1 span]
    e3: ("Stalin")       --[head_of_government]--> (?c1)                   [DRAFT]
    e4: ("Roosevelt")    --[head_of_government]--> (?c2)                   [DRAFT]
  [Timeline Layer (t --->)]
    1) e2 (Winston_Churchill): [ts=1940-05-10, te=1945-07-26] (dur: 1903d) | gap_before(e1): 0d
    2) e1 (Clement_Attlee):    [ts=1945-07-26, te=1951-10-26] (dur: 2283d)
    -- Constraints & Active Windows --
    c1 [IMMEDIATELY_BEFORE(e2, e1), strict]: SATISFIED (e2.te == e1.ts)
    c2 [OVERLAP(e2, e3, e4)]: Running Overlap(e2) = [1940-05-10 .. 1945-07-26] -> Active filter for {e3, e4}
  </gq_state>
  ```

---

## 4. 两阶段训练管线规范（SFT Cold-Start + Online GRPO）

### 4.1 Stage 1：真实交互拒绝采样 SFT 冷启动（`sft_data_gen.py` & `train_sft.py`）

1. **禁止伪造“开局全知”的 $G_0$**：
   - 使用强教师模型（如 DeepSeek-V3 / GPT-4o）在**完全相同的 `BiLayerEnv` 环境**中盲跑多轮 Rollout（不给教师模型泄露标准答案或底层 Schema 表），在物理溯源通过的 strict 题表上合成完整轨迹。通过动作协议、EM/Set-F1、双层溯源和新环境逐步重放的有效样本全部保留，不按图纠错比例删减。
   - **保留真实的自纠错轨迹**：特别保留那些 `$G_0$ 使用自然语言粗短语或主客体方向相反 $\rightarrow$ 观察 `<evidence>` 后通过 `<evolve>` 翻转方向/对齐关系/消歧/松弛时间窗最终答对` 的轨迹（占比仅作多样性监控，不设置后置保留配额），教会基座模型（如 `Qwen2.5-7B-Instruct` / `Qwen3-4B` / `Llama-3.1-8B-Instruct`）“看证据动态改图”的元能力。
2. **Selective Loss Masking（选择性损失掩码）**：
   - Token 序列中，System Prompt、User Question、`<evidence>...</evidence>` 以及 `<gq_state>...</gq_state>` 的标签掩码严格设为 `m_t = 0`（不计算 Loss）；
   - 仅对 Agent 自主生成的 `<think>`, `<init_gq>`, `<retrieve>`, `<evolve>`, `<answer>` 计算交叉熵损失。

### 4.2 Stage 2：在线多轮 GRPO + 拓扑逆向课程 + 双层可验证奖励（`train_grpo.py`）

基于 `verl`（或 `TRL` + `vLLM` 在线多轮环境引擎），设置最大交互轮数 `T_max = 10`（约支持 1 次初始化 + 4~5 次单 Subquery 探查与演化），Group Size $G = 6 \sim 8$。

#### A. 拓扑-时序逆向课程学习（Topological-Temporal Reverse Curriculum）
- 将无轨迹标注的 QA 训练集按复杂度分为两档：
  - $\mathcal{D}_{\text{hard}}$：多跳依赖、多时间约束耦合、时间区间算术/重叠/排序题（如 `MultiTQ-Multiple` 全集 + `TimelineKGQA Medium & Complex`）；
  - $\mathcal{D}_{\text{easy}}$：单跳事实/时间查询（`MultiTQ-Single` + `TimelineKGQA Simple`）。
- **课程调度**：前 $40\%$ 训练步（$t \le T_0$）**100% 采样 $\mathcal{D}_{\text{hard}}$**，迫使策略激活多步 `<retrieve> -> <evolve>`、时间窗收缩与查空回溯策略，防止模型坍缩到 `<init_gq> -> 一步瞎猜 <answer>` 的捷径陷阱；$t > T_0$ 后按 `7:3` 混合 $\mathcal{D}_{\text{hard}} \cup \mathcal{D}_{\text{easy}}$。

#### B. 双层自验证奖励函数（Verifiable Bi-Layer Reward，无需人工标注中间轨迹）
严禁像传统 ToolRL 那样死板规定第几步必须调哪个函数（否则再次锁死探索顺序！）。总奖励 $R(\tau) \in [-0.2, 1.2]$ 由三项完全可规则自验证的信号组成：

$$R(\tau) = R_{\text{outcome}}(\tau) \cdot \mathbb{I}_{\text{grounded}}(\tau) + R_{\text{format}}(\tau) + R_{\text{progress}}(\tau) - P_{\text{step}}(\tau)$$

1. **终点答案奖励 $R_{\text{outcome}} \in [0, 1]$**：
   - 单值答案（单实体、精确日期/年份、持续时间、排名、布尔/`No Answer`）：规范化匹配正确得 `1.0`，否则 `0.0`；
   - 多实体集合答案（如 MultiTQ / CronQuestions 中的多答案题）：采用集合 **F1 Score $\in [0, 1]$** 连续给分（彻底激励全量集合绑定，惩罚漏掉 `Malaysia` 的残缺答案！）。
2. **双层图防幻觉溯源门控 $\mathbb{I}_{\text{grounded}} \in \{0.2, 1.0\}$**：
   - 检查 `<answer>` 中的实体或时间数值是否确实出现在终态 $G_K$ 的已绑定 `bindings` 或 `Timeline Layer` 推导出的区间/时长/交集中（对于 `"No Answer"`，要求 $G_K$ 中确实观测到 `EMPTY` 边或 `Overlap = EMPTY`）。
   - 若正确且可溯源，门控系数为 `1.0`；若模型未绑定有效图证据全靠内部参数蒙对答案，系数降为 `0.2`（杜绝投机记忆）。
3. **格式合法性与双层图推进奖励 $R_{\text{format}} + R_{\text{progress}} \in [-0.2, 0.2]$**：
   - 若破坏协议（如 `<init_gq>` 缺失、单次 `<retrieve>` 塞入多个 `edge_id`、伪造 `<evidence>`、JSON 解析失败），直接给 `-0.2`；
   - 格式完全合法得 `+0.05`；
   - **图状态净推进分（最高 `+0.15`）**：统计轨迹中成功使某条边从 `DRAFT/EMPTY` 转变为 `BOUND` 的有效 `<evolve>` 比例，以及成功在 Timeline 层收紧活跃窗口的次数（与最终是否答对解耦，给长链难题中走对前 3 跳的 Rollout 提供密集梯度信号！）。
4. **冗余死循环微惩罚 $P_{\text{step}}$**：
   - 对完全相同的 `(edge_id, mode, t_cond)` 重复调用 `<retrieve>`，每次扣 `0.05`；在正常步数上限内按实际需要增加合理探索步**不扣分**（保护复杂题的多跳与自纠错探索）。

---

## 5. 模块结构与评测消融规范

### 5.1 推荐工程目录结构
```text
bi_layer_agent/
├── schema.py             # OrdinalDate / TimeSpan / TemporalFact / BiLayerEvidenceGraph 数据结构
├── hybrid_engine.py      # 词表级 E5+FAISS+词法混合召回 + pair_index + 有序时间轴切片引擎
├── bi_layer_env.py       # 多轮 Gym-style Rollout 环境：解析 <init_gq>/<retrieve>/<evolve>，渲染 <evidence>/<gq_state>
├── prompts.py            # 第 3 节规范化 System Prompt 与格式化解析校验器
├── reward.py             # 第 4.2.B 节双层自验证奖励函数（含 F1 + 溯源门控 + 图推进分）
├── sft_data_gen.py       # 教师模型在线环境交互采样 + 自纠错轨迹保留过滤 + Masked SFT 数据导出
├── train_grpo.py         # 对接 verl / vLLM 的多轮在线 GRPO + 拓扑逆向课程调度器
└── eval.py               # 支持 MultiTQ / Timeline-CRON / Timeline-ICEWS (In-Domain & OOD) 评测与消融
```

### 5.2 必跑预检（Pre-flight Calibration）与核心消融开关
1. **数据预检脚本（写死配置前先自动扫描一遍数据集）**：
   - 校验日期粒度格式（含早于 `1677` 年的日期解析测试）、多答案评估指标（Hits@1 / Set EM / F1）、以及 `Timeline-CRON` 中持续时间与排名题的标准答案单位/排序方向（如天数 vs 年数、`1` vs `"1st"`），将输出规范自动注入数据集对应的轻量级 `AnswerFormatHint`（仅声明输出单位格式，绝不泄露解题流程）。
2. **`eval.py` 必带消融与诊断指标**：
   - **消融实验**：
     - `Full BiLayer-R1 (SFT + GRPO + Reverse CL)`
     - `SFT-only`（验证去除了硬编码 Workflow 后，GRPO 相比 SFT 的大幅跃升！）
     - `w/o Timeline Layer`（移除顶部时间轴投影、活跃窗口推导与交集对齐，仅保留结构层文本时间戳）
     - `w/o Dynamic Evolution`（锁定 $G_0$ 结构与初始 Top-1 对齐，禁止 `<evolve>` 改写语义/结构，复现静态工作流在 OOD 上的退化）
     - `w/o Reverse Curriculum`（对比正向/均匀采样与逆向课程）
   - **过程诊断统计**：除 `Hits@1 / Exact Set EM / F1` 外，自动统计不同难度题型的**平均图更新次数 $\mathbb{E}[K]$**、**$G_0 \rightarrow G_K$ 触发语义/结构修正的比例（Self-Correction Rate）**、以及 **平均每轮上下文 Token 消耗**。
