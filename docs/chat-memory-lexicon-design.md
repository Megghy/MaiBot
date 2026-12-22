# ChatMagicContext 群梗词条化与旧表达/黑话管线退役设计文档

> 状态：已评审待实施（AGY + Codex `gpt-6.3-astra` 联合收敛版）  
> 日期：2026-12-22  
> 关联模块：`src/maisaka/memory/chat_memory/`、`src/maisaka/memory/heuristic_injector.py`、`src/webui/routers/chat_memory.py`、`dashboard/src/routes/resource/chat-memory/`

---

## 1. 背景与线上实证诊断

### 1.1 旧 `expression`（表达方式）与 `jargon`（黑话）运行实况
基于主力运行实例（`10.10.0.2`，近 7 天 `llm_usage` 与 `MaiBot.db` 统计）：

1. **`expression` 后台空转高消耗，实际注入率为 0%**
   - 近 7 天累计触发 **2,139 次模型/向量请求（646,616 Tokens）**，高于同期 `maisaka.replyer`（134 次）+ `maisaka.planner`（74 次）+ `chat_memory_*`（550 次）之和：
     - `expression.selection.profile_probe`：1,026 次（36,252 Tokens，来自 `ExpressionVectorService` 启动补建探针）
     - `expression.check`：552 次（363,396 Tokens，来自历史裁切触发的 `ExpressionLearner` 自省审核）
     - `expression.selection.index_batch`：442 次（13,972 Tokens，来自历史补建与新学表达向量入库）
     - `expression.learner`：119 次（232,996 Tokens，来自 `runtime._trigger_trimmed_history_learning`）
   - `expressions` 表累计 **3,445 条**，仅 5 条 `count > 1`，绝大多数为泛化句式模板（如 `"粗口式调侃或发泄 -> 直接用粗口如'吃屎去'"`）。
   - 线上开启 `replyer_retro_prompt = true` 后，`MaisakaGeneratorBase._prepare_maisaka_reply_context` 直接短路返回空上下文，`retro_prompt.py` 亦硬编码置空 `expression_habits_block`；且泛化句式模板一旦注入反而会破坏自然语气、诱发“粉红大象”式套话复读。
2. **`jargon` 已停更且与直达 Replyer 路径错位**
   - `[jargon]` 配置已处于 `use = false, learn = false`（260 条记录中 `is_complete = 1` 为 0）；
   - 代码上 `build_jargon_reference_message` 仅挂载在 `reasoning_engine.py`（Planner 路径），占日常对话约 95% 的插件直达 Replyer 路径完全不经过该注入链。

### 1.2 “土拨鼠 / 异鼠”新梗漏记与误认复盘（2026-12-22 16:20）
群友先单发《三角洲行动》抖音热门 AI 咧嘴土拨鼠对比梗图（VLM 描述为 `"一只站立咧嘴大笑的土拨鼠…她是不是没有得吃哈哈币"`），21 秒后追发 `"dy都是异鼠谁能绷住"`，机器人仍回复 `"这土拨鼠咧着大牙笑得太抽象了"`，且事后 `chat_memory` 未沉淀出可检索的 `异鼠` 词条。全链路存在 5 处断点：

1. **摄入丢弃单发图片**：`MemoryMessage.from_message` 用 `MEDIA_PLACEHOLDER_RE` 剥离 `[图片：...]` 后若无剩余文本直接返回 `None`，导致含 200 字 VLM 描述的纯图消息未进入 Historian 窗口。
2. **同窗采信识图字面词**：Replyer 缺少“群友明确命名优先于识图外观描述”约束，同窗口已出现 `"异鼠"` 时仍沿用 VLM 字面的 `"土拨鼠"`；跨窗口切分时亦缺少尾部只读 overlap，易把“上图 + 下句命名”切成两段。
3. **抽取为事件流水而非词条映射**：Historian 仅输出叙事性 `lore_candidates`（`"群友围观《三角洲行动》AI土拨鼠梗图后刷屏…"`），未绑定 `异鼠 ↔ 咧嘴土拨鼠/得吃哈哈币` 的词义与视觉特征。
4. **Dreamer 12 小时 / 20 条闸门与 24 条混装挤压**：`lore_candidates` 在 `pending` 期间不进 FTS5 与向量索引；等到 Dreamer 执行时，一次性聊天事件（如 `"公积金买5070Ti"`）与通用黑话混在 `max_group_lore = 24` 内竞争，近期候选 `DROP` 率达 67%。
5. **检索剥离识图文本 + `< 4` 字前置拦截**：`Retriever._query_text` 同样删空 `[图片：...]`，纯图回合无法触发检索；`build_focus_query` 在拼接前文前先按 `len(meaningful) < 4` 判 trivial 返回空串，2~3 字黑话（如 `"异鼠"`、`"童站"`）被直接跳过。

---

## 2. 核心架构决策

```mermaid
flowchart TD
    Raw["原始群聊消息（保留非空 [图片：VLM描述]）"] --> Buf["WindowBuffer\n当前窗口 + 前窗口末尾 3 条只读 Overlap"]
    GL_Hit["本地预匹配当前窗口命中的既有 group_lore (0~5 条)"] --> H
    Buf --> H["Historian（对照既有词条输出 create / revise / touch）"]
    H -->|"所有时间线事件（永久保留）"| C["compartments"]
    H -->|"群友事实与个人梗候选"| PC["person_candidates"]
    H -->|"create 新词条 / revise 演化纠错 / touch 保活\n（单窗最多 2 条写变更，直通幂等生效）"| GL["group_lore (active)\nkind: slang | meme | gag\n+ dirty_review 标记"]
    H -->|"低置信词条 / 桥段型 gag"| LC["lore_candidates (pending)"]
    PC & LC & GL --> D["Dreamer（全局跨词条合流、瘦身去噪、分级衰减）"]
    D --> PM["person_memories"]
    D --> GL

    Query["当前焦点消息（文本 + 识图描述）"] --> R["Retriever"]
    GL -->|"1. title / alias 归一化精确匹配（豁免 <4 字限制）\n2. Canonical Doc FTS5 + Embedding + Rerank\n3. 纯图非泛词视觉门控"| R
    PM & C --> R
    R -->|"被动词义理解参考（防粉红大象）"| Replyer["Planner & Retro Replyer 共享注入"]
```

### 决策 1：三层统一演进（方案 3A），不新增第 4 类 `target_type`
保持 `chat_memory` 现有三种正交记忆类型不变，**原地将 `group_lore` 升级为结构化的群共梗 / 黑话 / 梗图词条层**：

| `target_type` | 职责边界 | 禁止混入内容 |
|---|---|---|
| `person_memory` | 特定群友的长期事实（`CORE`）与个人老梗（`BANTER`） | 群公共黑话、无特定归属的流行梗 |
| `group_lore` | 群共享黑话/固定接话词条（`slang`）、梗图/外部 meme 本群指代（`meme`）、高复用群内名场面（`gag`） | 一次性日常事件流水、泛化语气句式模板（如“用反问/粗口调侃”） |
| `compartment` | 永久保留的时间线对话切片（`p1/p2/p4`） | —（承担全部一次性事件回溯） |

**取舍依据**：`group_lore` 在现有工具（`query_memory`、`manage_memory`）、WebUI 与注入器中本就定义为“群共梗”。若另建第 4 类 `group_lexicon`，会在 RRF 融合、工具选型、WebUI 分栏与自然语言归属（如 `"那只能自费了"` 算梗还是黑话）上制造人为割裂。用 `group_lore.kind` 区分即可零摩擦复用全套基础设施。

### 决策 2：双速写入与动态演化——`create / revise / touch` + Dreamer 全局精修（拒绝“初见定死”）
若 Historian 看不见既有词条且写入层只做单调集合并集，会导致词条要么“第一次半生不熟就定死”，要么“被局部新窗口盲目覆盖丢掉原始定义”。为此引入**“既有词条对照输入 + 三态演化操作 + Dreamer 脏标记复检”**闭环：

- **预注入命中的既有词条（零额外 LLM 调用）**：Historian 调用模型前，先用当前窗口文本在本地匹配已有的 `0~5` 条相关 `group_lore`（精确标题/别名 + FTS5，耗时 `< 1ms`），将其当前 `id / title / aliases / visual_cues / content` 一并传入 Historian 上下文。
- **三态即时操作（`create` / `revise` / `touch`）**：
  1. **`create`（新梗初建）**：具备真人强证据（明确定义/纠错，或同窗/overlap 内“视觉/语境锚点 + 真人命名”，排除 `[BOT]` 自造词）时，直接写入 `active` 并建索引，下一轮立即可查。
  2. **`revise`（语义演化 / 本土化二创 / 纠错覆写）**：当窗口内既有词条出现**新衍生梗点**（如从外部梗图延伸出固定配音台词或本群特指某人的用法）、**新视觉变体**，或**群友顺口纠正早期误解**时，Historian 对照旧定义输出融合或修正后的完整 `content`、`aliases`、`visual_cues`（允许剔除早期错误标签，而非死板只增不减），即时更新索引并将 `needs_review = 1`。
  3. **`touch`（日常复读保活）**：群友仅正常使用该梗、无新语义增量时，只更新窗口级 `seen_count += 1` 与 `last_seen_at`（若原为 `archived` 自动唤醒），不改写释义、不重算向量。
- **防污染与全局收敛**：单次 Historian 窗口最多执行 `2` 条 `create/revise` 写变更；无强证据的低置信候选与 `gag` 仍进 `lore_candidates`；Dreamer 运行时除处理 `pending` 候选外，同步审视 `needs_review = 1` 的词条，完成跨词条合流（如将分散建立的同源梗合并）、长释义瘦身去噪与过气老梗分级衰减。

### 决策 3：保留图片语义 + 3 条只读跨窗 Overlap + 同窗群友命名优先
1. **图片消息摄入**：区分无描述空标签（`[图片]`、`[动画表情]`、`[表情包]`，继续跳过）与含 VLM 实质描述的 `[图片：...]`（保留进入 `MemoryMessage`，并在序列化给 Historian 时显式标记为视觉描述）。
2. **3 条只读 Overlap**：`ChatMemoryService` 在内存维护 `last_historian_tail`（最多 3 条 `MemoryMessage`），随新窗口一并传给 `Historian.summarize()` 并标注 `[前一窗口只读上下文，仅用于指代消解与图文梗名绑定，勿重复总结]`；overlap 不计入新 `compartment` 的 `start_ts`、`end_ts`、`participants_json` 与 `msg_count`，仅在当前窗口成功提交后推进 tail。
3. **同窗口防“指鹿为马”**：在 Replyer 视觉上下文说明中增加单句约束——*识图文字仅描述画面外观；若同一聊天窗口内群友已明确叫出该图的专有梗名或纠正叫法，优先采信群友命名，勿用字面物种/外观词覆盖梗名*。

### 决策 4：Canonical Document 统一索引 + 短词快路径 + 纯图防泛词门控
1. **统一索引文档（`build_canonical_lore_document`）**：
   正常写入、更新与启动修复统一按以下结构拼装文本，同时用于 `memory_fts` 与 `memory_embeddings`（抗 VLM 措辞漂移，例如 `"露齿坏笑的旱獭 + 得吃哈夫币"` 仍可命中 `"咧嘴土拨鼠 + 得吃哈哈币"`）：
   ```text
   term: 异鼠
   aliases: 鼠鼠；AI土拨鼠；三角洲鼠鼠
   definition: 《三角洲行动》抖音 AI 咧嘴土拨鼠梗图专称，常配“她是不是没有得吃哈哈币/哈夫币”
   visual_cues: 站立；咧嘴大笑；露齿；土拨鼠；旱獭；得吃哈哈币
   usage: dy都是异鼠谁能绷住
   ```
2. **短词精确快路径**：
   - `Retriever` 先用归一化后的当前消息匹配本群 `active` `group_lore` 的 `title` 与 `aliases`；一旦精确子串命中，豁免 `< 4` 字 trivial 过滤，且保底保留 1~2 条不被 Rerank 淘汰；
   - 修复 `build_focus_query` 顺序：短焦点消息先拼接紧邻前文再做 trivial 判定。
3. **纯图（Visual-Only）召回门控**：
   - 焦点消息含 `[图片：...]` 时提取其视觉描述参与检索；
   - 若无 `title`/`alias` 文本命中（纯靠图片描述召回），过滤内置泛化视觉词集合（`梗图、动漫、搞笑、表情、图片、人物、动物、文字、截图、配字`），必须满足 **命中 `>= 2` 个非泛化 `visual_cues`** 或 **同时达到高语义阈值（初始 `vector >= 0.65` 且 `rerank >= 0.78`，可配置）**，且纯图召回最多注入 `1` 条 `group_lore`。

### 决策 5：被动词义注入 + 彻底剪除旧 `expression` / `jargon` 运行时死链路
1. **防“粉红大象”注入格式**（Planner 与直达 Retro Replyer 统一经由 `heuristic_injector -> chat_memory_service` 注入 `User 1`）：
   ```text
   【群梗与黑话词义参考（仅供听懂群友用词或认出梗图原型，顺其自然接话；切勿为了展示记忆主动堆砌黑话或强行科普梗义）】
   - 异鼠（亦称：三角洲鼠鼠 / AI土拨鼠）：《三角洲行动》抖音 AI 咧嘴土拨鼠梗图专称，常配“她是不是没有得吃哈哈币”
   ```
2. **剪除旧系统运行时死链路（参照 `A_memorix` 清理标准）**：
   - **直接移除运行时调度与钩子**：移除 `src/main.py` 中的 `expression_vector_service` 启停并删除该服务；移除 `src/maisaka/runtime.py` 中 `ExpressionLearner` / `JargonLearner` / `JargonMiner` 实例化、向量补建与历史裁切触发分支；移除 `src/maisaka/reasoning_engine.py` 中 `_refresh_jargon_reference_message`；移除 `src/plugin_runtime/hook_catalog.py` 中 `register_expression_hook_specs` 与 `register_jargon_hook_specs`。
   - **平滑兼容边界**：`bot_config.toml` 配置模型暂保留一轮 `[expression]` / `[jargon]` 字段解析兼容（标记 deprecated，不触发任何后台任务或读写，防止旧配置启动报错）；`MaiBot.db` 中旧 `expressions`、`jargons` 表物理保留只读，提供一次性离线脚本仅将 `jargons.is_jargon = 1` 且释义明确的有效词条挑选导入 `group_lore(kind='slang')`，彻底丢弃 3,445 条泛化句式模板。

---

## 3. 数据模型与接口演进明细

### 3.1 SQLite Schema 增量迁移（`chat_memory.db`）
对 `group_lore` 与 `lore_candidates` 执行幂等列扩展：

```sql
-- group_lore 扩展
ALTER TABLE group_lore ADD COLUMN kind TEXT NOT NULL DEFAULT 'gag';
ALTER TABLE group_lore ADD COLUMN canonical_key TEXT NOT NULL DEFAULT '';
ALTER TABLE group_lore ADD COLUMN aliases_json TEXT NOT NULL DEFAULT '[]';
ALTER TABLE group_lore ADD COLUMN visual_cues_json TEXT NOT NULL DEFAULT '[]';
ALTER TABLE group_lore ADD COLUMN usage_example TEXT NOT NULL DEFAULT '';
ALTER TABLE group_lore ADD COLUMN confidence REAL NOT NULL DEFAULT 0.5;
ALTER TABLE group_lore ADD COLUMN needs_review INTEGER NOT NULL DEFAULT 0;
ALTER TABLE group_lore ADD COLUMN provenance_json TEXT NOT NULL DEFAULT '[]';

CREATE UNIQUE INDEX IF NOT EXISTS idx_group_lore_session_canonical
ON group_lore(session_id, canonical_key)
WHERE canonical_key != '';

-- lore_candidates 同步扩展
ALTER TABLE lore_candidates ADD COLUMN kind TEXT NOT NULL DEFAULT 'gag';
ALTER TABLE lore_candidates ADD COLUMN aliases_json TEXT NOT NULL DEFAULT '[]';
ALTER TABLE lore_candidates ADD COLUMN visual_cues_json TEXT NOT NULL DEFAULT '[]';
ALTER TABLE lore_candidates ADD COLUMN usage_example TEXT NOT NULL DEFAULT '';
ALTER TABLE lore_candidates ADD COLUMN confidence REAL NOT NULL DEFAULT 0.5;
```

- **存量平滑迁移**：现有 `group_lore` 记录默认填充 `kind = 'gag'`、`confidence = 0.5`，并由现有 `title` 计算归一化 `canonical_key`（若存在重名则自动加序号或合并后建唯一索引），不丢失任何线上已沉淀内容。
- **容量与分类淘汰**：`max_group_lore` 默认值由 `24` 调整为 `128`（单条 `content` 上限放宽至 `96` 字）；超容量归档时按 `kind` 分级计分（`slang`/`meme` 低衰减常驻，`gag` 高衰减优先归档入冷库，归档后仍保留冷库索引可按需唤醒）。

### 3.2 归一化与幂等碰撞规则（`store.py`）
- `normalize_lore_key(text)`：执行 `unicodedata.normalize("NFKC", text).casefold()`，剥离首尾与内部空白及中英文标点符号，保留原始汉字字形（不做同音或繁简强合并）。
- `upsert_group_lore_lexicon(...)`：
  1. **支持 `create` / `revise` / `touch` 三种语义**：
     - `touch`：仅递增窗口级 `seen_count`、刷新 `last_seen_at`（若为 `archived` 则重激活；`forgotten` 状态一律拒绝自动复活，尊重用户显式遗忘指令），不触发向量重算。
     - `revise`（或 `create` 碰撞既有 `canonical_key`）：当 Historian 基于既有词条输出修订时，允许用融合/纠错后的新 `content`、`aliases`、`visual_cues` 更新原记录（消除早期残缺或错误标签），置 `needs_review = 1`，同步刷新 FTS5 与 Embedding；若未携带既有词条快照发生碰撞，则对 `aliases`/`visual_cues` 取并集并置 `needs_review = 1` 交由 Dreamer 裁决。
  2. `canonical_key` 未命中但归一化文本唯一命中某条既有记录的 `aliases`：定向更新/保活该条记录。
  3. 命中多条记录的歧义 `alias`：不自动覆盖，降级写入 `lore_candidates` 交由 Dreamer 或人工处理。

### 3.3 工具与 WebUI 联动
- **`query_memory` / `manage_memory`**：`target_type` 枚举保持 `person_memory | group_lore | compartment` 不变；`query_memory` 渲染 `group_lore` 时带出别名提示，`manage_memory(action="forget")` 将状态置为 `forgotten` 后直通 Upsert 不会将其重新唤醒。
- **WebUI `Chat Memory` 页面**：保持现有「群友 / 群梗 / 情景」三栏结构不变，在「群梗」新增/编辑弹窗中补充 `类型 (slang/meme/gag)`、`别名标签 (aliases)`、`视觉线索 (visual_cues)` 字段；同时从侧边栏与路由中移除已退役的旧表达/黑话学习管理入口。

---

## 5. v3 升级：多模态视觉记忆、厚索引薄注入、联网查梗（3A）与以图搜图（3B）

> 状态：实施中（2026-12-22）

### 5.1 实测标定结论
- **`qwen3-vl-embedding`（Alibaba DashScope，2560 维，预处理 `chat_memory_v1`）**：
  - `异鼠` 原图 vs 漫画中栏裁剪：`0.9408`；vs 无字脸部裁剪：`0.7612`；无字裁剪 vs 水平翻转：`0.9475`。
  - 4 张无关梗图/表情包（含 `"鼠鼠生气了"` 橘猫表情包）：`0.1081–0.3243`。
  - 默认视觉图像阈值：`visual_image_threshold = 0.72`（归档 `+0.06`）。
- **SerpApi Google Lens**：`POST https://serpapi.com/image` 直传压缩 JPEG（≤450 KB）取 `image_id`，再调 `GET /search.json?engine=google_lens`；无字裁剪 `异鼠` 首位命中 `养鼠鼠三角州 | TikTok`。
- **Google Cloud Vision (`WEB_DETECTION`)**：保留多适配器支持（`X-Goog-Api-Key` header + base64），可与 SerpApi 随时切换对比。

### 5.2 第一层：多模态视觉记忆 + 表情包接入（纯本地）
- **放开表情包描述**：`split_media_text()` 同时解析 `[图片：...]` 与 `[表情包: ...]`，仅丢弃无描述空占位。
- **`MemoryMessage.media_refs`**：保留 `(media_type, image_hash)` 元组，Historian 转写注入 `img_1..img_N` 短期引用，支持 `lore_updates`/`lore_candidates` 绑定代表图（每词条最多 3 张）。
- **新增表**：
  - `lore_visual_assets(id, session_id, lore_id, media_type, image_hash, caption, source, created_at, UNIQUE(lore_id, image_hash))`
  - `visual_embeddings(image_hash, media_type, model_key, embedding BLOB, updated_at, PRIMARY KEY(image_hash, model_key))`
- **零浪费双路召回**：本群无任何已绑定代表图时 0 次 `image_embedding` 调用；有资产时先查 `image_hash` 精确命中（0 调用），再跑 `qwen3-vl-embedding` 图→图余弦召回，命中后绕过纯文本视觉线索门控。

### 5.3 第二层：厚索引、薄注入
- `group_lore` 增量新增 `origin`（≤48 字）、`keywords_json`（≤12 项）、`enrichment_status`、`enriched_at`；`lore_candidates` 新增 `origin`、`keywords_json`、`media_refs_json`。
- `content` 上限放宽至 `180` 字，`aliases`/`keywords` 上限 `12` 项。
- `build_canonical_lore_document` 索引全量字段；Replyer 注入维持精简格式：`- [过往群梗] {title} [{origin}]（亦称：{aliases[:4]}）：{content}`。

### 5.4 第三层 3A：后台异步文本查梗补全
- 复用 `WebSearchService`（`model_task_config.web_search`），仅对 `kind in ('meme', 'slang')` 且 `enrichment_status == ''`、缺出处或低置信度的词条异步触发一次查询（query ≤100 字，兼容 DeepSeek 128 字限制）。
- 受 `web_enrichment_enabled` 与 `web_enrichment_daily_limit`（默认 5 次/日/会话）约束；`memory` 模型严格校验 `matched: bool`，不匹配标 `no_match` 不改写。

### 5.5 第三层 3B：受控按需以图搜图工具
- 配置放在 `model_config.toml`：`web.image_services`、`web.image_search_daily_limit`（默认 20）、`model_task_config.image_search`（最多选 1 个服务，适配器支持 `serpapi_lens` 与 `google_vision`）。
- 缓存与配额表：`reverse_image_cache(image_hash, adapter, result_json, created_at)`、`reverse_image_usage(id, session_id, adapter, image_hash, created_at)`。
- Planner 工具 `reverse_image_search`（仅分配服务后启用）：依次执行本地视觉记忆查重 → 外部结果缓存命中 → VLM 描述隐私拦截（生活实拍/聊天截图/订单/二维码/证件禁外发） → 单群日限额 → 外部调用并缓存。
- `manage_memory` 新增 `action="remember_meme"`，可将确认的梗图定义连同 `image_hash` 写入 `group_lore` 并立即建立视觉向量。

1. **阶段一：剪除旧 `expression` / `jargon` 运行时死链路**
   - 移除后台向量服务、裁切历史学习器、Planner 专用黑话匹配与内置学习 Hook，保留配置解析兼容与旧表只读。
   - **验收**：启动无报错，运行期间 `llm_usage` 中 `expression.*` 与 `jargon.*` 新增调用严格为 `0`。
2. **阶段二：`chat_memory` 升级（Schema + Overlap + 直通 Upsert + 视觉/短词检索）**
   - 完成 `store.py`、`historian.py`、`dreamer.py`、`retriever.py`、`prompts.py` 改造与完整单测覆盖（跨窗图文绑定、幂等合并、`forgotten` 防复活、短词精确召回、纯图泛词拦截）。
3. **阶段三：WebUI 表单扩展 + Replyer 视觉命名优先级微调**
   - 更新 `src/webui/routers/chat_memory.py` 与 `dashboard/src/routes/resource/chat-memory/` 表单及类型检查。
4. **阶段四：真实快照离线回放验收**
   - 使用 `2026-12-22 16:20~16:46` 主力群真实消息流回放 Historian，验证无需等待 Dreamer 即可即时生成含视觉锚点的 `异鼠` active 词条；
   - 回放 `16:21:50` 快照以及“单发异鼠图片无配文”“单发短句‘又是异鼠’”“单发普通二次元表情包（负样本）”四组场景，确认正样本精准认出 `异鼠` 且自然接话、负样本零误召回。
