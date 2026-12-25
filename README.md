Lightning-RAG

如果你有大量资料，希望有个轻量本地知识库，方便查询，并且还能脱离云端LLM服务器，永久本地离线免费使用，那这个软件就是你想要的，抛掉一大堆各种依赖，底层实现直接解析提取各类文件，应用体积仍远小于同类软件，发布 DMG 约 44MB（含内置语义切片模型与 cppjieba 中文词典），约为同类软件的 1/20，向量存储磁盘空间占用可以压缩20倍，性能基本无损，打破了SQLite的功能限制，实现真正的ANN支持，可以存储不限量的文件，数据量大时，检索不会明显变慢，如果你喜欢尝鲜使用各种新的模型，可以在配置里随意切换各环节的模型，享受DIY的乐趣，随时体验最新模型的能力。

Lightning-RAG 一个使用swift实现的极简超轻量RAG，可以纯本地使用（2B以上模型即可，所有主流电脑都可以轻松运行，如果要使用agent能力，建议主模型4B以上，如果只是当知识库使用，可以直接使用2B模型，辅助模型建议2B（知识图谱抽取实测 0.8B 无法稳定输出完整关系行，只能抽出个别实体，不建议用于图谱构建；0.8B 对长文本摘要效果也偏弱，虽然已经使用了map-reduce方式处理长文本，但主要影响后台自动生成的全书摘要和章节摘要的质量，优点是速度约为 2B 的两倍、资源占用更少），并指定使用各环节使用的模型，swift直接实现针对pdf，epub，mobi/azw3，word，html等各类文件的解析、识别、抽取、清洗、格式化，也提供可单独使用的信息抽取工具，速度极快，可作为本地知识库使用，或阅读辅助工具使用，内置极简Agent，交互过程中进行多层信息压缩控制，把上下文控制在30k以内，可以从skill库学习和检索，并自动蒸馏使用过程中的经验形成新的skill，在使用中形成个性化的各项能力，具备成长性

macOS 原生自主 Agent。控制流是**三态自动机 + 五级上下文压缩**，能力层是工具集，经验层是事实抽取与 L4 蒸馏，知识层是 **SQLite + sqlite-vec + FTS5** 的本地 RAG + 本地知识图谱，支持五种检索策略（local / global / hybrid / mix / naive）。图谱构建支持逐切片实体/关系抽取、同名聚合与描述归纳、无向关系合并、UNKNOWN 占位、SwiftGraph 内存图与快照、增量更新；检索支持高低层关键词三路召回、实体/关系反查 chunk、轮询去重、度数/weight 合成排序与 token 预算；知识图谱未构建完成时自动回退 naive。

**RAG 四种召回模式**（配置窗口「RAG模式配置」四选一，切换即切换检索链路）：
- **向量检索模式**（默认）：jina-v5 单向量 + Matryoshka + int8 入库，FTS5 + 向量 RRF 融合 + 二值粗筛 + 可选 ANN + reranker；切片正文先入库、embedding 后台异步补齐。
- **极速检索模式**（ColBERT 多向量）：jina-colbert-v2 多向量 + 残差量化写独立 `colbert.db`，簇心粗筛 + MaxSim 精排；大分片进上下文、其余作引用气泡；编码同样后台异步补齐。
- **决策判定模式**：BM25 粗筛原文切片 → 字符级 3-gram BM25 抽核心句代表切片 → PKU-KCL-Meteor 决策模型批量判定相关性 → 返回得分最高的 TopN；不依赖 embedding。
- **Wiki 模式**（v1.5.0 新增，v1.5.10 成熟）：点「构建知识 Wiki」，用辅助模型（不可用时主模型 isolated 兜底）把已同步切片蒸馏成 markdown 词条页，写入独立 `<ragDir>/wiki/wiki.db` 的 FTS5 索引；按 **6000 字符/批**（±20% 自适应）分批蒸馏，每批最多 2 轮补抽（新主题覆盖塌缩时追加），首轮输出无法解析时附格式约束重试一次；随批附章节目录树与已有词条清单做增量合并。构建结束自动跑 **质检闭环**（`WikiVerifier`：分层抽样 → 疑点聚合 → 逐句机械修复 → 写回），再跑 **归并 pass**（LLM 只产出「谁并入谁」计划，机械执行正文并入、aliases 并入与全库双链改写；同主题散页 `-extended`/`-N` 变体自动收敛；段落级去重同标题 ≥85% / 逐字 ≥95% 判重）。**切片级溯源**（v1.5.7）：frontmatter 不再内联 source_chunks，词条→来源切片映射改经 `wiki.db` 查询；**跨 slug 近复写护栏**（v1.5.10 后）：`titleIndex` 归一化锚定同主题散页，避免重复词条反复抽取。检索用 jieba 分词后按 BM25 加权命中（标题 10 / 标签 5 / 双链 3 / 正文 1），命中后回读词条原文，top-1 进上下文、其余作引用气泡。不依赖 embedding / reranker / 向量回填。可勾选「启用Dreaming模式」（wiki 选项卡）：主模型空闲且知识源有更新（文档清单/内容哈希指纹变化）时后台自动重建，用户交互或维护任务在批次边界抢占中断、下次空闲续建，参考 RSI 的空闲轮询机制；构建完成产出 `build-report.json` 含覆盖/空壳/复读残留等统计。另有只读质量报告脚本 `scripts/wiki-quality-report.py <wiki目录>` 供离线排查。

前三种模式同步时都先把切片正文落库（FTS 立即可检索），向量/编码由后台补齐；完备状态与「补做向量」按钮在配置区可见。manifest 按切片存储归属分组（向量/决策共用 `index.sqlite`，极速用 `colbert.db`），模式切换互不触发全量重建，只有源目录切换才重建、内容变化走增量。Wiki 模式不参与同步管线与 manifest 分组：词条由显式构建生成，源内容变化后需重新构建 Wiki。

**回填完备标记与参考索引分区**（v1.5.11 / v1.5.12）：每个分区的 `index.sqlite` 在补扫确认「无有正文却既无向量也不在 pending 的切片」后，于 `meta` 写入 `vector_backfill_complete`，值为索引指纹 + 切片数 + 二值状态的签名；下次启动或同步末尾签名一致时直接跳过全表补扫，大库不再卡几分钟。签名随配置/切片数变化自动失效，重建/清空显式清除；正常同步写入（新切片已入队）保留并刷新标记，决策/wiki 模式的不入队写入才清除，扫描无缺口但 pending 未排空也照常落标记，避免回填期间每秒重复全扫。**自动参考索引分区**（v1.5.12）：启动时扫描 `<workspace>/rag_data/` 下的文件夹，只读校验 manifest、`index.sqlite`、表结构和切片数完整后，作为「附加参考索引」经 `ragDirOverride` 直接绑定目录导入——**不依赖本机源目录路径哈希**，不改 `config.knowledgeZones`、不参与同步/回填/图谱/Wiki 构建。参考分区并入多库联合检索，结果 id 带 `ref:` 前缀；文件夹消失自动移除。目录每 15 秒轮询一次、忙时等空闲；只导入与当前 RAG 模式一致的分区，大纲工具暂不覆盖参考分区。

中文 FTS5 已改为 cppjieba 预分词：入库走 QuerySegment（`CutForSearch`）展开长词提升召回，查询走 MixSegment（`Cut`）保留短语语义；cppjieba 词典约 13MB，随 App 内置，资源缺失时自动回退 `NLTokenizer` + CJK bigram。实测短文本分词吞吐从约 4.2k 句/s 提升到 205k～233k 句/s；2,000 文档基准下 FTS 库体积从 2.82MB 增至 3.49MB（+23.5%），未出现翻倍。

新增 RSI（Recursive Self-Improvement）自改进基础设施：SPAR 九阶段周期覆盖探针设计、基线评测、失败挖掘、有界提案、确定性门、非回归验收、回验回滚、合并、反思与经验库；状态留在 Application Support 的 `Lightning-RAG/RSI/`，不污染用户工作区。`rsi_enabled` 默认关闭，`rsi_canary_stage` 默认 0（仅观察：固定探针评测 + 失败挖掘 + 周期报告）；阶段 1 才允许探针设计与提案 dryRun，阶段 2 才允许验收通过后合并 harness，阶段 3 另允许经验晋升。合并后的 harness 在下次重建 Agent（重启 / 换模型 / 应用配置）后才对用户会话生效。确定性门前置泛化守卫与 manifest 归一化，防止为单个探针打特例补丁。

详细模块设计与事务/检索流程见 [软件设计文档](docs/软件设计文档.md)。

## 环境要求

- macOS 14+
- Swift 6.3+ 工具链（Xcode 26+）。依赖 `mlx-swift 0.32.3` 的 `Package.swift` 声明 `// swift-tools-version: 6.3`，SwiftPM 依赖解析会强制要求工具链 ≥ 6.3.0；旧工具链构建时报 `Dependencies could not be resolved because 'mlx-swift' >= 0.31.5 contains incompatible tools version (6.3.0)`（仅影响从源码构建，运行打包好的 DMG 不受影响）。本项目在 Swift 6.4 工具链验证
- 本地模型（可选）：
  - LLM：MLX-LM / MLX-VLM 模型目录、GGUF 文件、ONNX 解码器目录（`input_ids` + `logits`，可选 `past_key_values`）
  - OCR VLM：MLX 模型目录、GGUF + mmproj；ONNX VLM 暂无通用图适配
  - Embedding / Reranker：ONNX 模型目录（含 `tokenizer.json`）、MLX 模型目录或 GGUF 文件
  - 默认 Embedding 为 `jina-embeddings-v5-text-nano-mlx-int4`（EuroBERT-210M，int4），首次启动时自动下载，未配置时开箱可用；`jina-embeddings-v5-text-nano-onnx-int8` 为可选后端
  - 默认 Reranker 为 `jina-reranker-v2-base-multilingual-onnx`（XLM-R base，ONNX int8，`model_quantized.onnx` 约 267MB），首次启动时自动下载，配置留空时开箱可用；RAG 全链路（切片 / 向量 / 召回 / 重排）无需配置任何本地模型，只需配置主模型与辅助模型
  - 默认主模型 `models/qwen3.5-4b-agentic-coder-v4-4bit-mlx`；辅助模型默认 `models/Qwen3.5-2B-MLX-4bit`，但默认**不启用**，需要在配置窗口显式勾选「启用」
  - 极速检索模式（可选）：`arlenecc/jina-colbert-v2-64-onnx-int8`（ONNX int8 约 560MB），选中该模式后首次同步时从 hf-mirror 断点续传下载到 `<workspace>/models`；不选中则不下载、不加载
  - 决策判定模式（可选）：`models/PKU-KCL-Meteor-0.8B-mlx-int4`（Qwen3.5 backbone + readout head，需 MLX-VLM 加载），目录随包提供；配置「决策模型路径」指定，不选中该模式则不加载
- 运行时已随包内置：
  - GGUF：llama.cpp 官方 XCFramework，进程内直接加载模型，不再启动 `llama-server`
  - ONNX：onnxruntime-swift，不再依赖 Python / `onnxruntime-genai`

## 构建与运行

```bash
swift build --disable-sandbox
swift run Lightning-RAG
```

> 如果出现 `swift-plugin-server` / 宏插件 `malformed response` 错误，是 SwiftPM 沙箱与 MLX 宏插件在部分工具链上的兼容问题；使用 `--disable-sandbox` 可绕过。正常环境可直接 `swift build`。
>
> 如果依赖解析时报 `contains incompatible tools version (6.3.0)`，说明本机 Swift 工具链低于 6.3（`swift --version` 确认），升级 Xcode 26+ 后重试。
>
> `Package.swift` 中的 ONNX Runtime SwiftPM 依赖有意使用本地路径 `.build/checkouts/onnxruntime-swift-package-manager`，不是远程 URL。干净克隆后需先恢复该 checkout 及本地 XCFramework，否则无法直接解析依赖；已验证的构建方式是设置 `ORT_POD_LOCAL_PATH=onnxruntime.xcframework` 与 `ORT_EXTENSIONS_POD_LOCAL_PATH=onnxruntime_extensions.xcframework` 后执行 `swift build --disable-sandbox`。这是当前源码构建的已知前置条件，打包好的 DMG 不受影响。

运行测试：

```bash
swift test --disable-sandbox
```

## 打包

```bash
scripts/package-app.sh release && scripts/package-dmg.sh
```

只产出单一形态：应用本体不含任何内置模型，语义切片（blink / potion）、jina embedding /
jina reranker 均在首次启动时从 hf-mirror 自动下载；启用 shimmer 稀疏检索时再从
`arlenecc/shimmer-multilingual-onnx-int8` 下载其 ONNX int8 模型。cppjieba 词典（约 13MB）随 App
内置，不参与下载。主模型、辅助模型与 OCR 需在配置中指定本地模型路径。按「打包 App
→ 打包 DMG」顺序构建，当前发布标签 `v1.5.14` 对应的验证产物为
`dist/Lightning-RAG-1.5.14.dmg`（约 44MB）。两个脚本的默认 `VERSION` 仍是 `1.4.17`，
发布时建议显式传 `VERSION=1.5.14`，也可通过 `package-dmg.sh` 的参数覆盖。
本地 ORT checkout 构建还需 `ORT_POD_LOCAL_PATH=onnxruntime.xcframework` 与
`ORT_EXTENSIONS_POD_LOCAL_PATH=onnxruntime_extensions.xcframework`。

测试覆盖（当前约 1800 个 XCTest；真实模型 E2E 在本地权重存在时随每次测试自动运行，缺少权重或需要外网/GGUF 等环境的用例会跳过）：sqlite-vec 事务写入/回滚、两段式 KNN、二值签名编码与 LSB-first 位打包、
    bin 表同 rowid 写入与覆盖率计数器、两阶段粗筛精排与 ANN 旁路、
    FTS5 中文分词（cppjieba QuerySegment/MixSegment 与回退路径）、RRF 混合检索、RAG 增量/删除清理、重排序 TopN 决定最终条数（关闭时回到调用方 top_k）、内置 reranker 的打包清单与默认配置解析（`localRerankerModel` / `localRerankerModelPath` 留空时仍回落到 App 内置 jina reranker）、EPUB/DOCX/HTML 解析、扫描版 EPUB 归一化 + OCR、PDF 文本层、Ovis 文本页快路径、NaturalLanguage 切片、切片参数一致性（模型窗口收口、检索呈现上限随切片放大、切片参数变化触发重建）、配置迁移与旧键兼容（含 `auto_preload_main` / `aux_enabled` 默认值、主/辅助 KV 复用与量化键的缺省跟随与读写往返）、Agent 工具循环、ask_user 续跑、checkpoint 同步、code_run 写护栏、L3 去重、大纲围栏，以及摘要溢出保留、代码围栏/中文换行/正文数字保留、技能索引入口回退、空库维度自愈、`models/` 相对路径解析，以及 KV 复用增量与完整 prompt 的逐 token 模板对齐、预热前缀对齐、清空对话时失效 KV cache；GGUF 模型路径/mmproj 解析、进程内 llama.cpp 框架加载、ONNX 缺少权重时的明确报错，合成 ONNX decoder 图的 past/present 管线，简单 HTML 表格转 Markdown、复杂表格保留 HTML、Markdown 语法/缩进保留、纯文本 HTML/实体/噪声清理、空行与空格密度压缩、跨目录副本与 content_hash 去重、手动向量去重保留最早入库切片并写副本 tombstone，以及切片缺失/旧版 manifest/失败页文件的增量重建。真实模型链路覆盖：jina-v5 的 `Query: `/`Document: ` 前缀 → 可配置 Matryoshka 维度（默认 128，可选 32/64/128/256/512/768）截断 → 重新 L2 归一化 → 用户选择的元素类型入库（默认 int8，128 维时 128B/行），同时从截断前原生
    768 维生成二值签名写入 `chunk_vectors_bin` → 查询 top1 与 `rag_tools(op="search")` 全链路；jina-v3 的切片 → embedding → 256 维 Matryoshka 截断 → 重新归一化 → int8 入库（256B/行）→ 查询 top1；nomic-int8 的 int8 + Matryoshka 512 召回与 fp32 全维（768）基线对比；以及内置 jina reranker 经 `LocalModelFactory` 加载 ONNX 后对相关段落打分（达到默认 0.45 阈值且高于强无关基线）；`RAGPipelineVerificationTests` 使用仓库 `models/`（可用 `EMBED_BENCH_MODELS_DIR` 指向 App 包模型）跑通 6 篇文档入库 → 22 切片 int8 → 混合检索 + RRF → 重排 → ANN → `rag_tools` 的 search / outline / status 全链路。

v1.5.14 另新增 `ShimmerIntegrationTests`（配置读写、模型加载/分词/编码、临时 SQLite 上索引构建与来源过滤后的离线检索）与 `HFModelDownloaderTests` 的 shimmer 目录条目用例（默认关闭不下载、启用后仓库/落点/白名单/文件过滤）。

定时任务有独立测试文件 `ScheduledTaskTests`：间隔/每日/每周/一次性规则与跨天跨月滚动、一次性任务只触发一次并自动停用、`schedules.json` 原子往返与缺字段容错、变更通知、`DispatchSourceTimer` 到期只触发一次、停用不触发、`run_now` 立即执行并更新运行时间、`schedule_task` 的 CRUD 与非法规则组合拒绝、工具 schema 与确认策略、Agent 注册工具并在关闭时停止调度器，以及 `runIsolated` 的计划隔离与恢复。

RSI 另有 `RSIFoundationTests` / `RSIFixedProbesTests` / `RSIProbesTests` / `RSIProposingTests` / `RSIEvaluationTests` / `RSIReflectionTests` / `RSISchedulerTests` / `RSIOrchestratorTests` / `RSIIntegrationTests`，覆盖冻结锚与工作区、固定探针与检查器、提案门、非回归与回验回滚、经验库 GC/晋升、空闲调度与抢占续跑、九阶段周期与真实会话轨迹参与挖掘；本轮加固另覆盖探针设计逐元素宽松解码、定向优先与固定探针轮转、取消轨迹不作为失败证据、manifest 预测归一化、泛化守卫拒绝探针特例、角色会话空输出重试与交付路径契约。知识 Wiki 另有 `WikiStoreTests`（frontmatter / 双链解析、BM25 字段权重与来源过滤、upsert 与全量重建事务、「构建 → 索引 → 检索 → 回读原文」全链路）、`WikiConsolidateTests`（归并计划宽松解析与链式重定向、机械合并正文段/aliases/全库双链改写、小库跳过）、`WikiTwoStageTests`（双阶段抽取、目录大纲驱动逐节填充）、`WikiRealExtractionValidationTests`（真实电子书抽取质量基线，门控 `WIKI_REAL_MODEL_TEST=1`）、`WikiVerifierTests`（分层抽样、疑点聚合 ≤6 条/页、逐句机械修复 correct/annotate/keep 三指令）、`WikiBuilderTests`（批次预算 6000±20% 自适应、多轮补抽 maxRoundsPerBatch=2、格式恢复重试、切片级溯源映射、跨 slug 近复写护栏）。章节摘要链路另有 `OutlineResolverTests`（anchorKey 四形态匹配、编号连续性缺章检测补节点）、`CoreOpinionExtractorTests`（CJK<15% 文献过滤、FACT_GUARANTEE_TOP=3 保真席位）、`BookSummaryEngineTests`（map-reduce 全书摘要、2-gram ≥0.85 跨章去重）、`BookSummaryCoordinatorTests`（章节-切片映射、后台 idle tick 重生成、chapter body hash 变化触发自动重做）。

HTML 与 Office 解析另有专项覆盖：HTML 保存页的本地 iframe / frameset 接力（取正文最多的一份）、big5 等老编码嗅探、依赖 JavaScript 的页面给出明确失败原因、含 `h1` 的 `<header>` 保留、裸文本节点与 `<li>` 内块级元素、结构化清洗档保留 URL/IP 与段落空行；DOCX 编号列表与 `w:br`/`xml:space`、脚注编号与末尾列表（含 id=1 真实脚注）、`styles.xml` 样式名解析标题、vMerge 纵向合并/页眉页脚/图片替代文本；XLSX 日期（含秒与虚构闰日）与百分比格式、公式与缓存值、共享字符串空格、合并单元格、注音跳过、多行单元格不拆表；PPTX 图片/图表替代文本、表格换行、回退排序与演讲者备注。旧版 Office 另有专项覆盖：OLE2 复合文档扇区/FAT/miniFAT 读取与损坏文件拒绝、`.doc` 字号标题/粗斜体/中文、`.xls` BIFF8 共享字符串/日期/百分比/公式与多 sheet、货币/千分位/科学计数格式与跳过单元格统计、`.ppt` 幻灯片顺序、标题正文、演讲者备注与 Windows-1252 文本，以及 PPT95/加密/空文档/记录超限的明确报错。独立 Markdown 转换另覆盖单文件输出、目录相对结构、同名后缀、单文件失败不中断整批、输出目录跳过与不支持格式拒绝。

知识图谱有独立测试文件（与长期记忆 memory graph 测试互不混用）：`KnowledgeGraphBuildTests`（实体/关系合并、快照、限额与收流保护）、`KnowledgeGraphVec0Tests`（vec0 与精确扫描一致、单表分区、旧库迁移）、`KnowledgeGraphIncrementalTests`（覆盖式更新、Section Context、三元组去重）、`KnowledgeGraphEndToEndTests`（多文档全链路 + 五种策略 + 新增文档增量）、`KnowledgeGraphExtractionBenchmarkTests`（缓存命中与并发抽取）、`KnowledgeGraphRealModelTests`（`KG_REAL_MODEL_TEST=1` 时用真实 2B/0.8B 验证抽取质量）。

## RAG MCP 服务（对外接入）

协议实现基于官方 [MCP Swift SDK](https://github.com/modelcontextprotocol/swift-sdk)
（vendor 在 `Vendor/mcp-swift-sdk/`，2025-11-25 规范：Streamable HTTP 传输、
协议版本协商、会话管理、SSE 流、Origin 防回绑校验均由官方实现承担）。
本机知识库通过 7 个 MCP 工具对外暴露：`ingest_document`、`delete_document`
（别名 `forget_context`）、`list_document`、`extract_metadata`、
`hybrid_search_with_rerank`、`get_document`——入库/检索/删除与 App 内功能
共享同一个知识库引擎，不影响原流程。

### Streamable HTTP（默认关闭）

配置窗口「高级设置 → RAG MCP 服务」：选择仅限本机 / 局域网 + 端口，启动后：

- 端点：`http://127.0.0.1:<port>/mcp`（局域网模式为 `http://0.0.0.0:<port>/mcp`）；
- 多会话：每个客户端 `initialize` 各自获得独立 `Mcp-Session-Id`，`DELETE` 显式终止；
- 安全（规范 MUST）：本机模式校验 Host/Origin 防 DNS rebinding，非本机来源 403；
  不支持的 `MCP-Protocol-Version` 返回 400；非 initialize 请求缺会话头 400、未知会话 404。

客户端（Claude Desktop / Claude Code 等支持 Streamable HTTP 的应用）接入示例：

```json
{
  "mcpServers": {
    "lightning-rag": {
      "url": "http://127.0.0.1:8080/mcp"
    }
  }
}
```

## 界面

界面语言随系统首选语言自动切换：简体中文环境显示中文，其余语言环境自动显示英文。菜单、窗口标题、按钮、标签、帮助提示、状态消息与弹窗均已覆盖；日志、system prompt、配置枚举值不受影响。实现见 `Sources/BaseAgentApp/Localization.swift`（`L()` 包裹 + 翻译表 + 词级兜底）。

- **主窗口**：左侧约 3/4 为对话区（流式正文、50ms 合并增量、自动滚动、工具调用气泡），底部居中 tokens 计数与输入框；右侧为任务计划（目标/步骤/当前进行中标记）、定时任务（规则/下次执行/上次结果，启停、立即执行、删除）与思考过程三段，下方状态栏显示模型、同步进度与 RAG 统计。模型协议里的 `<summary>…</summary>` 不进入对话正文，其内容转入右侧思考过程。
- 输入框 Enter 发送、Shift+Enter 换行；中文输入法正在组合候选词时 Enter 放行给 IME 确认候选，不会误发送或清空已输入内容。
- 底部状态栏按顺序显示「模型加载中… → 模型加载成功 → 模型预热中… → 预热结束 → 就绪」，加载/预热期间带进度指示并禁用发送；失败时显示「模型加载失败」或「预热失败」。
- **右上角按钮**：「配置」和「日志」各自打开独立窗口；日志窗口含日志/工具调用两个页签。
- **配置窗口（Agent 模型配置）**：
  - 主模型：本地模式 / OpenAI 兼容接口二选一，默认本地模式。
  - 本地模式：模型类型（MLX-LM / MLX-VLM / ONNX / GGUF）、本地路径与目录选择、`context`/`KV 上限`/`temp`/`top_p`/`min_p`/`top_k`/`repeat`/`batch`/超时/「思考」「KV复用」「KV量化」「Flash Attention」开关，以及「启动时预加载」复选框、「加载模型」「卸载」。`KV 上限` 对应 `kv_cache_max_tokens` / `aux_kv_cache_max_tokens`，设为 0 表示跟随 Context；`batch` 对应 `prompt_batch_size`（辅助模型为 `aux_prompt_batch_size`），控制 prefill 每次前向的 token 上限，`0` 表示使用 MLX 默认值。「思考」「KV复用」「KV量化」紧跟在参数后面同一行（窗口较窄时整组开关换到参数行下一行，仍同行显示），仅在消费它们的后端（MLX-LM / GGUF）出现：`KV复用` = `llm_kv_reuse`（辅助模型 `aux_llm_kv_reuse`），`KV量化` = `kv_cache_int8`（辅助模型 `aux_kv_cache_int8`）。`Flash Attention` = `flash_attention`（默认开启，主/辅共用）：MLX 使用未量化 KV 走 Metal fused attention、`GGUF` 强制 `flash_attn_type=ENABLED`；`GGUF` 可与 `KV量化` 叠加（llama.cpp 提供 `fa_q8_0` kernel，实测组合正常），`MLX` 因上游量化缓存不走 fused kernel，二者只能取其一（开启时 KV 量化自动停用）。M3+/M4 或纯注意力模型收益更明显。主/辅助两套开关各自独立：主模型默认思考开、复用开、量化开；辅助模型默认思考关、复用关（后台摘要/事实抽取用后即清，避免长 KV 常驻）、量化跟随主模型。主模型思考模式是主引擎推理与工具决策的前提，不能为了降低工具路由延迟而默认关闭；后台摘要/事实抽取始终请求级强制关闭。
  - API 模式：Base URL、API Key、模型下拉与「获取模型」，同一组参数与「应用配置」。
  - 辅助模型：标题后带「启用」复选框（对应 `aux_enabled`，默认关闭）。本地模式同主模型布局（含独立的「KV复用」「KV量化」开关），默认 `models/Qwen3.5-2B-MLX-4bit`；未启用时「加载模型 / 重新加载」按钮禁用。
  - 启动时按 `auto_preload_main`（默认开启）预加载主模型；辅助模型仅在 `aux_enabled=true` 时加载。关闭主模型启动预加载后，需在配置窗口手动点「加载模型」；同步结束后的模型恢复不受影响。未指定模型时使用默认主模型 `models/qwen3.5-4b-agentic-coder-v4-4bit-mlx`。加载会真正把参数应用到新创建的模型实例。
  - Agent 区底部「运行参数」行：「最大迭代」（`max_iterations`，默认 15，1...50），修改后点该行「应用配置」保存。
- **配置窗口（工作目录配置）**：独立于 RAG 模式的一个配置区，`工作目录` 单独一行；`源目录`（原「知识库目录」）行内紧跟四个操作按钮：应用配置 / 同步知识 / 停止同步 / 向量去重（排查并清理向量库内重复的切片，保留入库时间最早的一份），按钮与目录选择在同一行排列（窗口较窄时不拆分）。切换源目录会换一套 ragDir → 触发全量重建；源目录内容变化只走增量。
- **配置窗口（RAG模式配置）**：原「知识同步配置」改名而来，顶部是四选一分段控件「RAG模式」：**向量检索模式 / 极速检索模式 / 决策判定模式 / Wiki模式**（默认向量检索）。切换模式即切换召回路径，下方只显示该模式的相关配置：
  - **向量检索模式**：Embedding 行 = 类型（FastEmbed / ONNX / MLX / GGUF）+ 本地路径 + 选择… +「语义切片」开关 /「切片大小」/「overlap」；Reranker 行 = 同布局 +「启用重排序」开关 /「TopN」/「候选池」/「阈值」。「启用重排序」对应 `rag_rerank_enabled`（默认开启），「TopN」对应 `rag_rerank_top_n`（默认 3，1...20），「候选池」对应 `rag_rerank_candidate_multiplier`（默认 3，1...5：候选池 = `max(调用方 top_k, TopN) × 倍数`），「阈值」对应 `rag_rerank_threshold`（默认 0.45，0...1），表示 reranker 之后保留的结果数量、候选池放大倍数与分数过滤下限；`rag_rerank_timeout_seconds`（默认 5s，0 = 不限制）控制 rerank 墙钟超时，超时回退 RRF 并只返回前 3 条。Reranker 行之后依次是「二值粗筛」开关与候选数 Stepper、`ANN设置` 分组标签、向量库与 ANN 索引合并行：向量元素类型（默认 int8；可选 int8 / fp32 / fp16 / bin）/ Matryoshka 模式与截断维（jina-v5 六档 32 / 64 / 128 / 256 / 512 / 768，其它模型保留 128 / 256 / 512） /「ANN 检索」与「自动构建」开关 / ANN 索引摘要与「构建 ANN 索引 / 停止构建 / 删除索引」，「重建向量库」按钮固定在该组行末。「ANN 检索」对应 `rag_ann_enabled`，「自动构建」对应 `rag_ann_auto_build`。「二值粗筛」开关对应 `rag_binary_coarse_enabled`（默认开启），候选数对应 `rag_binary_coarse_candidates`（默认 200，50...1000，步进 50，关闭时禁用）。二值可用时全局检索由它取代 ANN，不可用或定向检索时自动回退原流程；主存储为 BIN 时该功能停用，旧库需重新同步后才会生效。高级区保留 PDF/EPUB OCR 引擎、OCR 模型（MLX / GGUF / ONNX）、mmproj、归一化/二值化，以及「RAG 参数设置」中的「查询超时」（`rag_query_timeout_seconds`，默认 5s，0 = 关闭）和「同步参数设置」中的「启动时自动同步」（`rag_auto_ingest`，默认关闭；开启后每次启动会自动增量扫描知识库，首次全量同步可能长时间占用 embedding 模型与磁盘 IO）、「同步并发」（`rag_ingest_concurrency`）、「OCR 并发」（`rag_vision_concurrency`）、「MLX 缓存」（`mlx_cache_limit_mb`）与「MLX 上限」（`mlx_memory_limit_mb`，0 = 自动）。向量库待重建时，红色提示显示在该合并行下方。  - **极速检索模式**：从原高级设置移入的 ColBERT 配置——量化残差（2bit / 4bit，`colbert_quant_bits`）、粗筛候选（10/20/50/100，`colbert_coarse_candidates`）、精选 topN（1/3/5，`colbert_top_n`）、「使用ANN」（`colbert_use_ann`）、「长度归一化」（`colbert_length_norm`）与「查询侧剪枝」（`colbert_query_prune`），以及「构建/续建向量索引」按钮与索引摘要；整条链路走 ColBERT 大分片多向量检索，普通 embedding 与向量库不参与。
  - **决策判定模式**：决策模型下拉（MLX-LM / MLX-VLM / GGUF，当前实现统一走 MLX-VLM 加载 readout，选其它项会提示并回退）+ 模型路径选择、粗筛数量（20/50/100，默认 50，`decision_coarse_candidates`）、「使用核心句判定」点选框（`decision_use_core_sentences`）、核心句数（3/5，`decision_core_sentence_count`）与判定返回 TopN（3/5/10，`decision_topN`）。下端说明「字符级 BM25 抽核心句 → 决策模型逐片判定 → 返回最相关 TopN」。
  - **Wiki模式**：「构建知识 Wiki」/「Wiki 构建中…」/「停止」按钮与「词条数」显示；把已同步切片蒸馏成 markdown 词条页并建立 BM25 加权索引（标题10/标签5/双链3/正文1），辅助模型优先、不可用时用主模型 isolated 兜底并提示。构建与同步、向量去重、ANN/KG 构建、模型加载/预热及对话互斥，可中途停止；无词条时检索给出「请先完成知识同步并构建 Wiki」的明确提示。
  - 向量/极速模式在各自配置区显示向量库完备状态（如「向量库：820/900 已就绪，80 待补做」），不完备时出现「补做向量」按钮手动触发补齐；状态不可用时不显示按钮。后台自动回填完成、ANN 构建完成后状态会自动刷新。
  - 高级区的「PDF OCR 设置」行末提供「转换工具」按钮，打开独立窗口，把单个文件或整个目录批量转换为 Markdown。复用知识同步的解析器（PDF / EPUB / MOBI / AZW3 / PRC / HTML / TXT / 图片，Office 支持现代格式 `.docx` / `.xlsx` / `.pptx` 与旧版 `.doc` / `.xls` / `.ppt`），沿用打开窗口时面板上的 OCR / PDF / 归一化设置快照；不写回 `config.json`，也不重建 Agent。目录递归时保留相对子目录结构，输出目录位于输入目录内会自动跳过；同批同名（如 `a.txt` 与 `a.html`）依次生成 `a-2.md`、`a-3.md`；单个文件失败不会中断整批。进度区显示当前文件、当前环节（解析 / 图片归一化 / 图片识别 / 清洗与 Markdown 转换）与总体进度，关闭窗口会取消仍在进行的转换。转换按文件体积分批并发：达到 32MB 的文件单独成批串行，其余文件按同步并发（最多 6）并行；PDF 解析按体积收紧页级 worker / 在途页并分批产图，内嵌大图先按目标尺寸降采样，超过 200MP 回退有界栅格化。转换只到写出 Markdown，不做切片、embedding 与入库。
- 确认弹窗默认按钮为「拒绝」；`ask_user` 的回答作为工具结果继续同一轮推理。
- RAG 状态在后台线程查询，不在主线程建库/COUNT；状态只读取来源总数与前 256 个来源名，大知识库不会把全部路径读入内存。连续应用配置只生效最后一次，旧同步完成后只重载它自己的引擎，不会影响新 Agent。

配置保存在 `~/.base-agent/config.json`，可在配置窗口修改；工作区默认 `~/base-agent-workspace`。

**自定义 system prompt**：首次启动会在 `<workspace>/assets/system_prompt.txt` 写出内置的 `BASE_SYSTEM_PROMPT`；之后每次启动读取该文件并替换内置提示词，可直接用文本编辑器调整模型行为规则，**重启（或重新应用配置）后生效**（会话期间保持不变，以免 system 前缀抖动使 KV cache 反复重建）。文件内容空白或不可读时本次回退内置提示词，且不会覆盖文件。它替换的是协议主体，L0 META-SOP 与 L1 全局索引仍按多级记忆机制追加在其后；轻量轮（纯寒暄/能力问询）使用内核的极简提示，不受该文件影响。内置提示词中的 `<summary>` 标签、`rag_tools(op="outline")` 起手式、工具状态词等是内核回注与测试的硬依赖，建议在原文基础上调整，不要整段删除。

**v1.5.14（当前）**：blink 语义切片默认化 + shimmer 稀疏离线检索通道 + 条件模型自动下载。
- **blink 语义切片**：语义分片模型可配置为 `blink`（默认，单文件 ONNX int8）或 `potion`；相似度阈值下限按模型区分（blink 0.05 / potion 0.15），模型切换进入切片签名，避免旧切片被沿用。
- **shimmer 稀疏检索**：新增 `ShimmerSparseEmbedding` / `ShimmerSparseRetriever`，支持 query/document 非对称稀疏编码、按 rowid 持久化 CSR 稀疏向量、离线点积检索与来源过滤。`rag_shimmer_enabled` 默认关闭，不改变现有 FTS5 BM25 / 向量 RRF / rerank 路径；启用后由 `RAGEngine.rebuildShimmerIndex()` 与 `RAGEngine.shimmerSearch()` 显式调用。
- **shimmer 自动下载**：`rag_shimmer_enabled=true` 时从 `arlenecc/shimmer-multilingual-onnx-int8` 下载 `model.onnx` + `tokenizer.json` + 小 JSON；显式 `rag_shimmer_model_path` 或 `BASE_AGENT_SHIMMER_MODEL` 决定落点与运行时解析。

**v1.5.12**：回填完备标记消除启动/同步全表补扫 + 参考索引分区自动发现 + 设置窗口路径选择修复。
- **回填完备标记**（v1.5.11 引入，v1.5.12 加固）：分区库 `meta.vector_backfill_complete` 用「索引指纹 | 切片数 | 二值状态」签名表达「无未入队的向量缺口」；启动 `kickBackfill()`、后台空闲补扫与同步末尾命中签名即跳扫。写入常规切片（`enqueuePending=true`）时保留并刷新签名，决策/wiki 的无入队写入才清标记，扫描无缺口即落标记（pending 未排空也不再重复扫）；慢扫描输出耗时日志便于诊断。大库不再每次启动卡数分钟。
- **参考索引分区自动发现**（v1.5.12）：`ReferenceIndexDiscovery` 扫描 `<workspace>/rag_data` 子目录，只读校验后经 `ReferenceIndexRegistry` 注入 `Agent`；`RAGEngine.ragDirOverride` 让导入分区脱离源目录路径哈希。参考分区只进 `multiZoneSearch` / `decisionMultiZoneSearch` 与分区总览，citation id 带 `ref:` 前缀；不写用户配置、不参与同步/回填/图谱/Wiki，忙时不做目录 IO，目录消失自动移除并关闭引擎。
- **设置窗口路径选择**（v1.5.12）：`NSOpenPanel` 改为视图树捕获的真实窗口挂 sheet，优先捕获窗口/点击所在窗口，标题匹配与 keyWindow 仅兜底，父窗已有 sheet 时退化为独立面板并主动前置；日志输出父窗标题与展示方式。修复「点击选择…没反应」再次复发。
- **同步性能**：`addTextsOnly` 不再无条件清除完备标记，避免每本书同步末尾都触发数分钟全表补扫。

**v1.5.11**：向量回填完备标记 + 启动跳过全表扫描（上述机制的首版）。

**v1.5.10**：Wiki 模式成熟 + 章节摘要四项修复 + 预热超时修复 + 跨 slug 护栏 + 切片级溯源 + 质检闭环 + 多轮补抽 + 格式恢复重试。
- **Wiki 构建全链路收敛**：批次预算从 20000 细化到 **6000 字符 ±20%** 自适应（`WikiBuilder.batchCharBudget=6_000`），`maxOutputChars=8_000` 防小模型复读循环；每批 **最多 2 轮补抽**（`maxRoundsPerBatch=2`）——首轮覆盖塌缩时附「只写新主题」约束追加；首轮输出无法解析时附格式约束再试一次；构建后自动跑 `WikiVerifier` 质检闭环（分层抽样 → 疑点聚合 ≤6 条/页 + 同事实去重 → **逐句机械修复**（correct/annotate/keep 指令，不再倾倒切片原文）→ 写回），再跑归并 pass 并新增段落级去重（同标题 ≥85% / 逐字 ≥95%）与同主题散页（`-extended`/`-N` 变体）收敛；**切片级溯源**（v1.5.7）：frontmatter 不再内联 source_chunks，词条→来源切片映射改经 `wiki.db` 查；**跨 slug 近复写护栏**：`titleIndex` 归一化锚定同主题散页，避免重复抽取；构建完成产出 `build-report.json`，新增只读排查脚本 `scripts/wiki-quality-report.py <wiki目录>`（覆盖/空壳/复读残留/悬空双链/sources 污染/FTS 索引）。
- **章节摘要四项修复**（commit `3bbaab7`）：① 章节摘要串页（`OutlineResolver` 新增 `anchorKey` 四形态匹配：相等 / 行⊇条目 / 条目⊇行 / 行包含条目黏行；编号连续性检测自动补缺失章节点）；② 脚注混入（`CoreOpinionExtractor` 入口过滤 CJK 占比 <15% 的 ≥30 字长句，拦截文献条目）；③ 目录缺章（目录页 OCR 漏印章节号时，通过编号连续性检测自动在前后锚点区间补插节标题节点）；④ 全书摘要重复句（`BookSummaryEngine` 小写化精确键 + 字符 2-gram 包含率 ≥0.85 判重，同句跨章只留最早）。
- **预热超时修复**（v1.5.8）：`MLXLLMService.preload()` 原来每次都等满 120s 墙钟上限；修复后正常路径快速返回，仅在 GPU 工作异常时才真正等待超时。
- **重写文本切片链路**（v1.5.9）：`TextChunker` 真实电子书验证，切片边界改为章节结构优先 + 小节不被跨节搬句子切散；Wiki 双阶段抽取（先目录大纲、再逐节填充）。
- **配置窗口路径选择框**（v1.5.7）：Wiki/Dreaming 等路径选择框修正为正确的 `NSOpenPanel` 行为。
- **新增模块**：`WikiVerifier`、`BookSummaryCoordinator` / `BookSummaryEngine` / `BookSummaryModels`、`OutlineResolver`（均在 `Sources/BaseAgentCore/RAG/` 下）；新增测试：`WikiTwoStageTests`、`WikiRealExtractionValidationTests`、`OutlineResolverTests`、`CoreOpinionExtractorTests`、`BookSummary*Tests`、`WikiConsolidateTests`（已在 v1.5.x 增补）。

**v1.5.3**：小版本增量，主要是 Dreaming 空闲自动构建（v1.5.2 引入后 v1.5.3 补齐抢占续跑、冷却与指纹持久化）与多分区 Wiki 汇总收尾。

**v1.5.0（历史）**：新增知识 Wiki 模式（第四种 RAG 模式）。`rag_mode="wiki"` 与向量/极速/决策四选一：用辅助模型（不可用时主模型 isolated 兜底）把已同步切片按来源分批蒸馏成 markdown 词条页（`<ragDir>/wiki/pages/*.md`），写入独立 `wiki.db` 的 FTS5 索引（标题10/标签5/双链3/正文1，jieba 预分词）；检索 top-1 回读原文进上下文、其余作引用气泡，命中即 `relevanceConfirmed=true`，`status` 增报 `wiki_pages` / `rag_mode=wiki` / `vector_backend=wiki-bm25`。多分区词条统一汇总，构建可与同步/去重/ANN/KG/对话互斥并中途停止；新增 `WikiStoreTests` 覆盖解析、索引与全链路。RSI 侧同时加固采纳路径：泛化守卫拒绝探针特例补丁、manifest 预测归一化、定向探针优先与固定哨兵轮转、取消轨迹不进基线、交付路径契约与角色空输出重试；采纳日志明示何时对用户会话生效。

**v1.4.30**：知识库全格式目录树统一提取与旧库重建；harness 工具结果数据边界、入参校验与确定性验收门；Release 构建启用 Osize / CMO / ThinLTO；MLX 预热 GPU 错误不再致命、退出看门狗超时硬退出，避免 Metal 与进程销毁并发崩溃。

**v1.4.29**：修复能力问询被误判为空转，避免旧任务与无关检索乱入。

**v1.4.28**：harness 系统优化与 RSI 缺陷修复。上下文预算随模型窗口自适应（默认取 90%）并引入 token 估算校准闭环；LLM 429/408 退避重试、只读工具自动重试、请求级只读结果缓存与统一工具截止时间；子智能体升级为受限只读工具循环（file/rag/skill/memory/web_search/recall_history），新增 `recall_history` 历史回溯与计划 `depends_on` 依赖；支持主模型失败 local↔api 降级、可选 shell 沙箱、API 模式默认请求 token 上限与 `task_outcome` 评估埋点；真模型测试改为 `RUN_REAL_MODEL_TESTS=1` 显式开启。RSI 侧修复探针设计隔离白名单缺失 `history_themes` 的潜伏缺陷（灰度开启即触发），并新增「模板占位符必须全部在隔离白名单内」的不变式测试。

**v1.4.27**：RSI 自改进基础设施、cppjieba 中文 FTS 分词与退出收尾加固。RSI 侧落地 SPAR 九阶段编排器、固定探针库、失败挖掘、提案/评测门、非回归门、回验回滚、谱系与经验库、空闲调度和检查点抢占；App 默认关闭 `rsi_enabled`，当时的接线为灰度模式（固定探针评测 + 失败挖掘 + 周期报告，不生成提案、不改 harness；现已由 `rsi_canary_stage` 分阶段替代）。FTS 侧入库改 QuerySegment、查询改 MixSegment，词典随包内置并保留 NLTokenizer + bigram 兜底；新增 `FTSIndexTextTests` 与 RSI 系列测试。退出侧 `applicationShouldTerminate` 用 10 秒看门狗等待收尾任务，RSI 周期最多等待 5 秒、闲时摘要最多等待 3 秒，超时也强制放行退出，避免窗口消失但进程残留。

**v1.4.14**：核心句提取增强与大返回压缩。新增 W_FACT=0.25 数字/实体保真信号（8 类模式）+ FACT_GUARANTEE_TOP=3 保真席位，修复小数点断句；RAG 检索返回的所有切片提取核心句后全部交给模型（不再只 top1），预算超限时自适应每路 top10→top5→top3 降级，按切片均分保覆盖；web_search/web_scan 返回 >2000 字时先提核心句（web 标题/URL 原样保留）再进上下文；新增 top3 核心句 vs top1 原文的真机对照基线。

**v1.4.13**：决策判定引入混合核心句提取。新增 `CoreOpinionExtractor`：多信号启发式（位置/观点词/中心度/长度）与 TextRank+观点词加权各取 top10、合并去重成最多 20 句；仅用于 `judgeBinary` 整段判定（抛开问句），短文本直通；分片相似度打分仍用原 query-aware BM25 3~5 句，两套机制分离且有测试守卫；修复决策门状态跨请求不重置 bug；历史提炼生产端默认关闭。

**v1.4.12**：知识库问答链路修复与 system prompt 精简。修复「RAG 已命中却转 web_search」的连锁失败：决策门证据摘要 180→600 字 / 3→5 条、`rag_tools(op="outline")` 不再重置检索预算、文档内容问句在 RAG 命中后拦截过早 web_search、意图空转时把已完成检索步骤标 done 并提示直接作答；system prompt 工具段只保留处理规则（BASE 3670→3047 字符，累计 -17%）；配置窗口「多级记忆管理」点选框并入运行参数行。

**v1.4.11**：多级记忆开关、批量任务防幻觉与轻量轮判定修复。新增「多级记忆管理」开关（默认关闭，L0/L1 不再常驻 system prompt，省约 2.6k 字符；`start_long_term_update` 自带分类指引与 L1 全文、`update_working_checkpoint` 逐轮回注，工具链完整可用）；修复 `compactJSON` 粗暴截断导致非法 JSON、提纯 prompt 引用不可见 L0；system prompt 与工具层加入大批量任务范式/完成计数防幻觉；修复「社会分区有什么」中「会」误判为能力问询（含 40+ 问句审查）；`file_tools(list)` 改为每批 100 条、报告总数与批次数、可逐批获取；L0 上限 4000→3000；状态栏去掉重复 token 计数。

**v1.4.10**：预热提速与工具清单完善。GGUF 前缀快照上限对齐 10240；折叠后二次 warmup 恢复主对话字节快照、跳过整段 prefill；启动期 GPU 仲裁；预热进度上抛状态栏并允许预热期提前输入；`file_tools(list)` 曾短暂改为全量输出；新增决策门重试与检查点改进。

**v1.4.9**：推理链路优化、GGUF 工具兼容与清空对话提速。决策模型每次打分输出可读日志（`[decision]` 含分数/阈值/PASS-BLOCK/候选）；决策门三阈值独立配置、设置窗口单行可调（0.30–0.95）；主界面上下文占用百分比 + 顶部「清空对话」按钮（保留 system 预热 KV 前缀）；GGUF 补齐 MiniCPM5 工具 XML 净化；GGUF 主对话折叠/清空后恢复前缀快照；预编译正则、正文短路、UI O(n²) 短路、日志 DateFormatter 复用等 CPU 优化。

**v1.4.8**：决策模型自动下载、技能判定、知识图谱多源融合与阈值拆分。决策模型缺失自动从 HF 下载（`arlenecc/PKU-KCL-Meteor-v1.5-0.8B-mlx-int4`，启动清单 + 运行时兜底双保险）；技能检索选择/加载/摘要注入三条路径全部接入决策模型判定；决策门三阈值独立配置；知识图谱抽取覆盖向量/极速模式全部知识分区并融合增强各检索模式；新增 Valen 决策模型后端（统一 `BinaryDecisionScoring` 协议）；修复外部切片反查、缓存内容哈希校验、关键词缓存与融合预算。

**v1.4.7**：工具 XML 正文净化、换模型提速与决策模型降级。`ContentSanitizer` 跨 chunk 累积净化器彻底剥离 MiniCPM `<function>` 与 Qwen/GLM4/Spark `<tool_call>` XML（真机双模型验证）；换主模型时折叠长历史为摘要避免首轮 40~80 秒卡顿；决策门失败后会话内禁用避免刷 WARN，决策模型不可用时不装配 judge。

**v1.4.6**：MiniCPM 兼容、多库工具与状态简化。MiniCPM5 工具调用全链路兼容（裸 `<function>/<paramname>`、CDATA、tokenizer 吞空格；真机实测首轮即正确调用）；修复 thinking 模型"想完就 EOS 正文为空"导致的 3 次意图空转；`rag_tools(op="outline")` 改为跨全部分区查书/列文档；`rag_tools(op="status")` 多库时只返回简洁概览；框架拒绝的工具原文纳入文本兜底并加诊断日志。

**v1.4.5**：知识库状态真实性与检索优先级修复。修复问「知识库里有什么」时模型编造分区名/文档数的问题——`rag_tools(op="status")` 的多分区总览改为直接查真实库（不依赖 UI 缓存），所有挂载分区都写入 status 快照，动态上下文不再静默丢弃未刷新的分区。强化"先 RAG 后联网"：KB HINT/内置 BASE/自定义 prompt/rag_tools 描述统一为"领域性问题先用 rag_tools 跨全部分区检索，无命中才 web_search"，修正过时 top1 描述与 source 矛盾。向量回填改用自适应子批调度器（与主 ingest 同策略，签名同步生成）；修复极速模式点"向量去重"误开向量库导致清空 manifest 的问题。

**v1.4.4**：多库联合检索重构与 prompt 优化。多库联合检索改为「每库粗筛 20 → 跨库 RRF 融合取 20 → 各库原精排(reranker/MaxSim)取 Top3」，前置 FTS 选库跳过无关库；新增「多库联合检索使用判定模型」可选开关（向量/极速配置区），启用则选库判定 + 融合后结果判定两次。ColBERT 模型跨分区共享，避免 N 库 N 份模型 OOM。折叠周期默认 8→18 轮、raw 窗口 10→20；MLX 预热快照上限 10240 token。L0/L1 上限收紧到 4000/1000，精简动态上下文与自定义 system prompt，修复多库/单库 source 策略矛盾。

**v1.4.3**：入库前 SimHash 近似副本排重。参考 `tools/SimHashDedupe.swift` 将 SimHash(64) + 4×16 位 LSH 近似去重并入主应用：解析/清洗转 markdown 后、切片入库前先做全局相似排重——与已入库文档高度相似的副本直接写 tombstone 跳过，不再切片/向量化。数字参与指纹（避免"第1个/第2个文件"等模板文档被误判），3-gram Jaccard 内容复核防指纹碰撞误判。旧库条目从 markdown 缓存补算指纹；两入库路径成功后登记指纹供后续比对。

**v1.4.2**：多知识分区与多库联合检索。新增 `KnowledgeZone`（领域名/源目录/启用/默认），可设定多个独立知识分区；每分区按源目录哈希自动隔离 ragDir/index.sqlite/colbert.db/manifest，解析→切片→入库→回填全线独立同步与去重。默认分区用于单库操作，多个挂载分区并行检索后按 RRF 融合（`分区:id` 复合键避免跨库 rowID 碰撞）；决策判定模式实现两次判定——先按对话/问句选库，各库 FTS 粗筛 50，加权 RRF 取 20，再按核心句判定取 Top3。配置窗口工作目录区改为每行「启用/设为默认/源知识库领域名/源目录/同步/停止/去重/删除」+「添加新知识库」，status 与状态栏显示多分区总览。全流程三轮审查实测：两库独立同步、存储隔离、配置往返重建、联合检索、决策两次判定（真实模型）均通过。

**v1.4.1**：检索融合与稳定性加固。**Weighted RRF**：向量/BM25 混合检索改为带权重融合（默认向量 0.7 / BM25 0.3），权重做成配置项加入向量与极速两模式配置区，两条检索链路（index.sqlite 与 colbert.db）都支持。**内核空转修复**：模型复述 `### [WORKING MEMORY]` / `### [PLAN]` 锚点提示不再被当成答复——流式转进思考区不污染对话气泡、意图空转门收敛、摘要折叠不再回注协议复述，修复「折叠后反复复读不往下走」。**极速检索模式**：修复 status 快照不写缓存导致「知识库里有什么」答不出已索引文档——文档列表统一读主库 documents 表（与 rag_outline 同源）；构建/续建向量索引按钮先应用配置再构建；向量库状态与构建按钮合并为一行。**稳定性**：修复 embedding 前向期间同步关闭数据库导致的批量回填失败（await 后重取连接）；ANN 自动构建改为回填完成后触发并尊重停止信号；RAG 状态自动刷新；完备态不可用时不显示补做按钮。

**v1.4.0**：RAG 三模式重构与全流程加固。**新检索模式**：新增第三种「决策判定模式」——用 PKU-KCL-Meteor 决策模型（VLM 加载 + readout hidden 打分，支持批量前向）对 BM25 粗筛切片做相关性判定；字符级 3-gram BM25（K1=1.6、b=0.4）抽取核心句代表切片；配置窗口新增「工作目录配置区」，「知识同步配置」改名「RAG模式配置」，向量/极速/决策三选一，各模式显示对应配置项。**异步向量化**：三种模式同步时切片正文先行入库（FTS 立即可检索），embedding/ColBERT 编码由后台异步补齐；进度落库、App 重启续做、向量模式自动补齐；完备状态展示与「补做向量」手动触发。**模式切换**：manifest 按切片存储归属分组（向量/决策共用、极速独立），模式切换互不触发全量重建，仅源目录切换重建、内容变化走增量。**全流程加固**：重建向量库按模式清对库；回填失败退避重试；停止同步停后台任务；ANN 构建等回填完成；决策模式解耦 embedding；修复极速模式 source 身份、单条失败阻塞、状态刷新、完备态误报等一批缺陷；166 项相关测试全过。

**v1.3.31**：MLX 生成并发崩溃修复与 UI 调整。**崩溃修复**：新增会话级生成硬屏障，新一轮 prefill 前等待上一轮 generation Task 真正退出，消除「prefill 与 decode 并发踩同一模型数组状态」触发的 `[eval] Attempting to eval an array without a primitive` SIGTRAP 崩溃；prefill 的 `TokenIterator` 构造包进 `withError`，MLX 底层错误转成可捕获的 Swift 错误（取消生成→等退出→裁/弃 KV），不再走全局 `fatalError` 杀进程，全局 fatal handler 保留为未覆盖路径的最后防线。**UI**：配置窗口「检索阅读模式」标签改名为「极速检索模式」。

**v1.3.30**：检索阅读模式专项加固与切片调整。**元数据**：目录/章节摘要/全书摘要统一存 `index.sqlite`，两种检索模式共用同一份文档元数据；新增不依赖 embedding 的仅元数据连接，修复首次同步空库无法登记目录的问题。**参数贯通**：`rag_search` 的 `top_k` 真正决定 ColBERT 气泡数（不再被面板 TopN 静默覆盖）；显式 `timeout` 及「0=关闭超时」在检索阅读链路生效。**全流程审查修复**：ANN 簇心缓存加锁消除数据竞争；删除失败保留 manifest 以便重试（残留切片不再永久滞留）；配置切换取消旧 Colbert 模型下载避免争写；force 同步按模式重置对应 ANN；稳定 rowID 替代随机 hash、残差损坏记录不再越界崩溃、LIKE 通配符转义、正文哈希扩至 128 位降低碰撞。**切片**：默认 8000→3000 字、下限 2500 字，目录结构优先且小节不被跨节搬句子切散。配置窗口「启用检索阅读模式」勾选文案简化为「启用」。

**v1.3.29**：检索阅读模式全流程审查与修复。**协议回显**：模型复述内核 `### [PLAN]` / `### [WORKING MEMORY]` 锚点不再进入答复正文（展示层剥离 + 内核回显检测 + KB 问题兜底代查）。**上下文**：检索阅读改为得分最高的 top-1 分片原文进上下文供 LLM 总结，其余分片仍作引用气泡。**token 剪枝**：文档侧逐 token 剪枝（标点/空白/停用词，保留实词）；查询侧新增「查询侧剪枝」选择框（轻量/不剪枝，默认轻量，保留疑问词与形容词）；两者均不改变位置对齐，文档侧变更通过 `colbert_token_prune` 签名触发存量库重建。**检索质量**：粗筛候选默认 50 全链路贯通并去掉硬编码下限/上限，MaxSim 长度归一化改为默认关（配置面板可开做 A/B）。**健壮性与性能**：修复 ANN 坏数据尾扫死循环、首批空批跳过清理、入库计数虚高、维度切换后 ANN 表缺失、status 的 ANN 字段恒假、source 注入无排序/上限膨胀；粗筛改批量 rowid→doc_id 映射消除 N+1 点查，ANN 实例与簇心缓存复用，文档编码每段只 tokenize 一次。

**v1.3.27**：修复检索阅读模式知识同步长时间无进展。**编码实现**：ColBERT 入库由「逐词编码」（每个词重复一次 24 层 XLM-R-large 前向，一本书数小时）改为「按 300 token 分段 + batch=8 整段编码」，一本 26.5 万字符书籍实测入库约 9.3 分钟；切片器不再把 ColBERT 当语义相似度模型逐句调用，改用结构与词法边界。**截断修复**：模型 `tokenizer.json` 写死 `truncation=300`，旧实现整段编码时会静默丢弃切片尾部 95% 正文，现按 300 token 分段后再编码。**可观测性**：模型下载（约 560MB）与切片编码每 30 秒输出 `[colbert]` 进度日志，不再出现长时间静默；ONNX 推理线程数改为物理核数（上限 8）。三文档冒烟语料两链路仍 6/6 命中，真实书籍查询 hit@1 2/2。

**v1.3.26**：新增**检索阅读模式**（`colbert_reader_enabled`）。解析之后的切片、embedding、入库、检索、精排由 ColBERT 多向量检索旁路接管：jina-colbert-v2 ONNX int8 + 残差量化写入独立 `colbert.db`，簇心粗筛 + MaxSim 精排 + 可选 ANN，分片不进入模型上下文、全部作为引用气泡供用户点开阅读。该模式与普通 embedding / 向量库**完全解耦**：embedding 不可用时同步与检索照常工作，普通 embedding 配置变化不再触发 ColBERT 重建，预加载、ANN 自动构建与知识图谱调度均按模式分流。同步修正引用来源：`document.source` 记录文件相对路径，气泡「来源」为文件名、「章节」为切片标题。新增 `RAGBenchmark` CLI 对比两种链路的 hit@1 / hit@k / MRR 与耗时（支持 `--no-embedding` 验证解耦）；三文档冒烟语料两链路均 6/6 命中，检索阅读平均耗时约 123ms，普通 RAG（含 reranker）约 456ms。（后续已调整：得分最高的 1 条分片进入模型上下文供 LLM 总结，其余仍作气泡展示。）

**v1.3.24**：新增 `web_search` 多引擎聚合搜索与 50 个备用检索源。主引擎（Google / Bing / DuckDuckGo / Brave / 百度 / 搜狗 / 360）并发查询，结果不足时按查询意图自动补位备用源；结果统一去重、过滤、排序，模型再从结果取真实 URL 交给 `web_scan` 读正文。系统提示要求本地知识库缺失信息主动搜索。内核同步收紧计划空转保护：`update_plan` 不再计为实际工作，计划闭合但零工具调用时强制真实工具，收尾时把无验证的 `done` 降级为 `skipped`；搜索类意图空转耗尽时内核代发一次 `web_search`。

**v1.3.9**：知识图谱抽取默认切到 JSON 格式并加固提示词。**格式可切**：`rag_kg_extraction_format` 默认 `json`（`entities` / `relationships` 数组），可改 `delimited` 兼容 0.8B 等小模型；两种格式缓存键隔离，配置文件中带 `_comment_*` 说明。**提示词加固**：正文代码围栏隔离、Section Context 标注不可信元数据、新增 relation/entity 与分隔符的 Wrong/Correct 反例、纯数字/年份不成实体、端点缺失提示补抽。**解析兜底**：4 段关系用 keywords 补描述，JSON 支持代码围栏与数组 keywords。**二次补抽**：首轮为空或末行残缺时追加一次只补漏请求。**崩溃修复**：图谱抽取并发默认改为 1（`rag_kg_max_concurrency`），修复 2B 四路并发导致 MLX 活跃内存 11GB、`mlx_async_eval` 触发 `EXC_BREAKPOINT` 的构建崩溃。**实测**：2B JSON 模式 19.5 秒抽到 7/7 实体、5 条有效关系；0.8B 仍不建议用于图谱构建。

**v1.3.8**：知识图谱抽取质量与性能收口。**限额可配**：单切片实体 20 / 关系 50 / 描述 100 字（`rag_kg_max_entities_per_chunk` / `rag_kg_max_relations_per_chunk` / `rag_kg_max_description_chars`），提示词、解析与落库三处同时生效；关系描述在归纳后再次截断。**收流保护**：模型输出 `<|COMPLETE|>` 后立即停止消费；同一实体对重复关系行累计达 12 条时提前取消生成（实测 2B 从复读到 6k+ 字符/123 秒缩到约 2.5k 字符/50 秒）。**抽取提速**：按切片内容哈希跨重建复用抽取结果、LLM 归纳结果缓存、支持独立会话的后端最多 4 路并发，阶段日志输出抽取/归纳/向量化耗时。**真机验证**：2B 抽取 4/4 核心实体与 5~6 条无向关系，0.8B 关系行字段残缺、有效关系为 0，不建议用于图谱构建。长期记忆侧同步补强事实抽取校验与邻域检索。

**v1.3.7**：新增 RAG 知识图谱能力与五种检索策略（local / global / hybrid / mix / naive）。图谱构建支持逐切片实体/关系抽取、同名聚合与描述归纳、无向关系合并、UNKNOWN 占位、SwiftGraph 内存图与快照、增量更新；实体/关系向量按 jina-v5 128 维重新归一化后 int8 写入 `kg_vectors` 与 vec0 单表 `kg_vectors_vec`；检索支持高低层关键词三路召回、实体/关系反查 chunk、轮询去重、度数/weight 合成排序与 token 预算；配置面板提供构建/停止/消歧与策略选择，未构建完成时自动回退 naive。

## 核心设计

### 1. 三态内核

`KernelLoop` 只有三个状态：`THINK → ACT → CONSOLIDATE`。LLM、工具分发、取消、日志全部通过 `KernelRuntime` 闭包注入，内核不依赖 Agent 与具体工具实现。

- **L0**：工具返回即捕获，硬上限 20k 字符。
- **L1**：注入前按预算裁剪工具结果（head + tail，HTML 标签白名单去噪，保留源码尖括号）。
- **L2**：旧轮次折叠为 `<summary>` / 工具名摘要。
- **L3**：超预算时折叠到 `raw_turns + 1` 轮，每 `kernelConsolidateEvery` 轮主动 consolidate（默认 8，构造时以 `kernelRawTurns` 为上钳位）；raw 窗口至少覆盖一个 consolidate 周期，避免每个用户回合都因窗口滑动而重建 KV cache；连续重复摘要按正文合并。
- **L4**：`start_long_term_update` 或长任务结束时用 LLM 蒸馏事实、经验与技能；自动续跑会跨段累计蒸馏请求，不会因分段而丢失。

### 2. 工具与能力层

工具由 `AgentToolFactory` 统一装配，按「合并后的组合工具 + 少量独立工具」组织（模型侧只看到下表的工具名，子操作通过 `op` 参数选择）：

| 工具 | 形式 | 子操作 |
| --- | --- | --- |
| `file_tools` | 组合 | `read` / `write` / `modify`（别名 `patch`）/ `list` / `search` |
| `web_search` | 独立 | 多引擎聚合搜索：7 个主引擎并发 + 50 个备用源按意图/延迟补位（自动取最快的 8 个）；返回去重排序的标题/URL/摘要 |
| `web_scan` | 组合 | `scan`（抓取并提取正文，JS 页面自动渲染）/ `render`（WebKit 渲染、等待选择器、执行 JS、截图） |
| `long_memory` | 组合 | `search` / `read` / `list` / `write`（记忆 Wiki，FTS5 BM25）/ `graph`（旧实体关系图兼容） |
| `skill_tools` | 组合 | `search` / `load` / `save` / `list`（blink + shimmer 混合检索） |
| `rag_tools` | 组合 | `search` / `outline` / `status` / `ingest` |
| `code_run` | 独立 | 受控进程内运行 Python |
| `shell_run` | 独立 | 受控 shell 命令 |
| `ask_user` | 独立 | 中断本轮并向用户提问 |
| `update_plan` / `update_working_checkpoint` / `start_long_term_update` | 独立 | 计划、工作便签、长期记忆蒸馏 |
| `schedule_task` | 独立 | `create` / `list` / `delete` / `enable` / `disable` / `run_now` |
| MCP 工具 | 动态 | `mcp_<server>_<tool>`（随服务端工具清单变化热更新） |

**Web 搜索（web_search）**：默认并发查询 Google / Bing / DuckDuckGo / Brave / 百度 / 搜狗 / 360 七个主引擎，每次请求随机桌面浏览器 UA，并分别适配各引擎的请求参数、跳转包装（Bing `ck/a`、Google `/url?q=`、DDG `uddg`、百度/搜狗 `/link`）与 DOM 结构。主引擎去重后不足 4 条、或成功引擎少于 2 个时，自动按查询意图从 50 个实测可用、按延迟排序的备用源（Wikipedia、StackExchange、npm/crates/RubyGems/Packagist/NuGet/Docker Hub/Hex/pub.dev、arXiv/OpenAlex/Crossref/Europe PMC/DOAJ、Google News/Bing News、Openverse/Open Library/Internet Archive/iTunes/Deezer/TVmaze/MusicBrainz、Yahoo! JAPAN/Wiby 等）中选最快的 8 个补位；也支持 `engines="backup"` 查询全部备用源或 `engines="all"` 查询主 + 备用。结果统一做 URL 归一化、跟踪参数清理、广告/检索页过滤、跨引擎去重和「引擎权重 × 位置 + 多引擎一致性 + 查询词命中」排序，输出受 7600 字符上限约束。需要正文时，模型从结果中取真实 URL 交给 `web_scan`。实现见 `Tools/WebSearchTool.swift` 与 `Tools/WebSearchBackupEngines.swift`。

**RAG 检索策略（少而精）**：用户问书/文档内容时，先 `rag_tools(op="outline")` 获取全书/章节摘要与结构树；若大纲摘要已覆盖问题则直接引用、**不再检索**；整体性问题（全书大意/主题）只搜前言/引言/导论，针对性问题只搜目标章节（检索词带上章节标题，`source=书名`）。内核在每次 `run()`（请求）内对 `rag_tools(op="search")` 设**硬上限（默认 5 次）**，`outline` 不再重置预算：超出部分不再真正调用，直接预置失败并提示「基于已检索内容与大纲摘要直接综合作答」，彻底杜绝同一问题反复换关键词 scatter 检索。

**检索即展示（Retrieval-as-Presentation）**：`rag_tools(op="search")` 的全部召回切片不再全量进模型上下文——只有相关度最高的 1 条切片进上下文供模型总结作答（图谱策略下实体/关系仍全量进上下文，原文片段同样只留 1 条），其余切片通过 `AgentCallbacks.onRetrievedChunks` 附加到回复气泡后供用户点开查看（含模型参考的 top-1，星标高亮）。点击气泡在独立「引用切片」窗口显示切片原文，`⌘[` / `⌘]` 或左右按钮切换同一回复内的相邻切片，避免切片截断造成的阅读断裂。无 UI 消费方（RAG MCP 服务）仍沿用 `searchFormatted` 的全量切片行为。

#### 知识图谱（RAG Knowledge Graph）

RAG 知识图谱与长期记忆的 **memory graph 是两套完全独立的实现**：前者面向知识库文档、按切片抽取实体/关系并参与检索；后者是 Agent 的长期记忆，二者数据、存储与测试互不混用。

- **五种检索策略**（`rag_retrieval_strategy`）：`naive`（原文召回，图谱能力加入前的实现，默认）、`local`（命中实体拉一跳邻居与关联边）、`global`（命中关系反查两端实体与度数）、`hybrid`（实体 + 关系轮询交织）、`mix`（实体 + 关系 + 原文切片）。只有图谱构建状态为 `complete` 时其余四种才可在配置面板选择；内容变化或图谱未完成时自动回退 `naive`。
- **构建**：在已完成切片上由辅助模型逐片抽取 `entity<|#|>name<|#|>type<|#|>desc` 与 `relation<|#|>src<|#|>dst<|#|>keywords<|#|>desc`，注入所在章节层级作为 Section Context。单切片限额可配：实体 20、关系 50、描述 100 字（`rag_kg_max_entities_per_chunk` / `rag_kg_max_relations_per_chunk` / `rag_kg_max_description_chars`）；同名实体聚合、类型 `/` 合并、文件来源合并，描述在至少 2 条时由 LLM 归纳；无向关系按实体对合并，`weight = max(累加权重, 去重来源数)`；关系中缺失的端点落 UNKNOWN 占位实体。
- **向量**：实体文本 `name\ndescription`，关系文本 `keywords\tsrc\ndst\ndescription`，关系额外写入正/反序两条 id（`#rev`）；文本先按 1000 token 截断，jina-v5 取 128 维后重新 L2 归一化并量化 int8；查询侧同样加 `Query: ` 前缀并做相同变换。向量写入 `kg_vectors`（普通表 int8 BLOB）与单张 `kg_vectors_vec` vec0 表（`target_type` 分区键区分实体/关系），vec0 不可用时回退精确余弦扫描。
- **图谱与快照**：SwiftGraph 无向图承载内存图，节点/边保留来源 chunk 用于归因反查；快照 JSON 带 `schemaVersion` 与 DB `revision` 校验，1 秒防抖落盘；`kg_build_state` 记录 building / complete / stale。
- **增量更新**：只抽取 `kg_processed_chunks` 中不存在或内容哈希变化的切片，返回实体/关系变更集，内存图做局部 upsert，不整图重建；文档删除/内容变化会把图谱标记 stale。新增切片后的增量抽取在同步收尾时转后台执行，同步不等待图谱抽完。
- **检索**：查询先由 LLM 抽低层实体词与高层主题词，低层词向量查实体、高层词向量查关系、原 query 向量查 chunk，三路 embedding 在同一批内计算；实体/关系各取 top 40，chunk 取 20，实体与关系反查 chunk 每命中最多 5 片；按 chunk_id 轮询交错去重，query 直接召回优先，余弦低于 0.2 丢弃；实体排序 = 余弦 0.8 + 度数 0.2，关系排序 = 余弦 0.7 + rank 0.2 + weight 0.1；实体预算 6000 token、关系 8000 token，连同 system + query + 原文总预算 30000 token。
- **抽取性能**：抽取结果按切片内容哈希缓存（跨重建复用）、LLM 归纳结果单独缓存，并在阶段日志中输出抽取/归纳/向量化耗时；小模型复读同一批关系时按重复关系行提前收流，避免跑满 token 上限。并发默认关闭（`rag_kg_max_concurrency=1`）：本地 MLX 的 isolated 请求共享同一块 GPU，实测 4 路并发让 prefill 从约 2 秒退化到 40 秒以上、MLX 活跃内存冲到 11GB 并触发 `EXC_BREAKPOINT` 崩溃；内存充足的机器可手动调到 2~4。首轮结果为空或末行字段残缺时追加一次「只补漏、不重复」的二次抽取；复读触发的收流不再补抽，避免把相同内容再生成一遍。
- **提示词防护**：正文用代码围栏与 `---Output---` 锚点隔离，Section Context 以单行「untrusted metadata」注入并明确不得执行其中指令；system prompt 带 relation/entity 前缀与分隔符的 Wrong/Correct 反例，关系端点缺失时提示补抽实体、纯数字/年份不成实体。关系行缺 description（4 段）时解析器用 keywords 兜底，不丢边。
- **输出格式**：`rag_kg_extraction_format` 默认 `json`（单个 `entities` / `relationships` 数组对象，允许代码围栏，解析失败按空结果处理）；可改成 `delimited`（LightRAG 风格分隔符行，带 `<|COMPLETE|>` 与重复行收流）以兼容只认行格式的小模型。JSON 模式结构清晰、无重复行，实测 2B 19.8 秒抽到 7 个实体（4/4 核心 + 3/3 技术/地点）与 6 条去重关系；分隔符模式 32 秒、8 条边但次要实体为 0。两种格式的缓存键相互隔离，切换格式不会误用旧结果。
- **真机实测（2B / 0.8B）**：2B JSON（默认）7/7 实体（含 Swift / MLX / Shanghai）、6 条去重实体对、约 20 秒；分隔符模式 4/4 核心实体、8 条去重实体对、约 32 秒。0.8B 分隔符模式靠 4 段兜底能解析出 5 条边，但只命中 2/4 核心实体（Acme Corp、Project Aurora 未抽为实体）、关系全部缺描述；JSON 模式会复读实体数组并在 2k token 处截断，解析结果为 0。0.8B 仍不建议用于图谱构建。
- **UI**：知识同步配置区提供「构建知识图谱 / 停止构建 / 实体消歧」与检索策略选择；未构建完成时图谱策略不可选。

所有文件类工具（`file_tools`）路径锁定在 workspace 内，并解析 symlink 防止逃逸。`code_run` / `shell_run` / MCP 调用按配置触发确认；`schedule_task` 的创建、删除与立即执行同样需要用户确认（确认框展示完整任务指令）。

**技能检索与执行（v1.5.20 / v1.5.21）**：技能静态索引存于 `<workspace>/.agent/skills.sqlite`，替代旧的 `_index.json` / `skill_vectors.json`。`SkillStaticStore` 用 blink int8 稠密 256 维（60%）+ shimmer-multilingual 稀疏（40%）加权 RRF 融合，`top_k` 默认 3、上限 5；按 SKILL.md 绝对路径 + 内容指纹增量同步，删除技能同步清理，模型签名变化时重建派生向量表。`SkillStaticRetriever` 在首次使用时由 `SkillStaticModelDownloader` 按需补齐缺失的 blink / shimmer（与 `RequiredModelCatalog` 目录/仓库同源，复用 `HFModelDownloader` 断点续传、单飞下载、失败 60s 冷却；关闭 `auto_download_missing_models` 时只回退词面扫描不联网）。`<workspace>/skills/need-deps/` 仍跳过扫描、召回与自动注入，可按路径手动 `load`。

候选技能只把**名称、描述、文件路径**注入上下文，由模型决定最终使用哪个；模型调用 `skill_tools(op="load")` 后，内核（`Loop.swift`）对成功的 `SKILL.md` 注入免除 L0/L1 裁剪与 spill 落盘，保证技能完整不截断。加载成功后 `SkillExecutionProtocol` 解析 `1. / 1) / 1、`、`## Step N`、`## Day N` 等步骤结构，自动生成 `[技能执行]` 计划并经 `onPlanUpdated` 推送到计划面板；内核按步骤监督执行，未执行步骤标为 `blocked` 并给出提醒，不会自动标 `done`。

技能保存会同时写 `SKILL.md` 与 `skill.json`：前者供模型加载，后者供关键词索引与兜底扫描；只有主技能目录是 `<workspace>/skills` 时才额外镜像到 `.agent/skills`，不会出现 `.agent/.agent/skills` 的嵌套路径；入口缺失时回退到实际存在的 `SKILL.md` / `prompt.md`。技能建议只针对真正需要学习的长任务：寒暄、问候、简单问询与一次性查询不进入重复请求统计；只有计划**至少 3 步**、所有步骤都已 `done`，且同一计划下用户中途**纠正或补充**过要求时，才会提示固化。`skill_tools(op="save")` 也会做同样校验，新建技能不满足条件直接拒绝；定时任务/无人值守任务不允许新建，更新已有技能不受此限制。模型一轮直接做完的 3 步以上任务也不会学习。没有计划的对话不会注入 `skill_tools(op="save")` 的周期性 TIPS，系统提示同样禁止对这类请求询问是否保存技能。

#### 长期记忆 Wiki（memwiki，v1.5.22 / v1.5.23）

`long_memory` 已重构为 wiki 模式：记忆以 markdown 词条存放于 `<workspace>/memwiki/`，SQLite FTS5 `memory` 表字段 `file_path`（UNINDEXED，命中后回读原文）、`title`、`tags`、`links`、`body`，BM25 权重 `10 / 5 / 3 / 1`；入库用 jieba `QuerySegment` 分词并解析 YAML frontmatter 与 `[[双链]]`，查询用 jieba `MixSegment`。`_index.md` 为人工导航索引，不入库、不参与检索；词条增删或索引缺失时重建。

- **8 类记忆**：`profile / preference / correction / constraint / procedure / entity / episode / taskStatus`；记录 `known_at` / `effective_at` 双时间轴、分类 TTL 与 `stability`。
- **生命周期**：过期遗忘并打 `forgotten` 标签（不再检索）；有效期内长期未使用降级 `archive`（仍可主动搜索、不自动注入）；反复使用提权；`sync()` 用 `ON CONFLICT DO UPDATE` 保留运行时状态，避免索引同步重置统计。
- **自动注入**：画像常驻；其余先过纯相关性阈值（BM25 `relevance >= 1.5`），再按 `user/scope/type` 结构化过滤，最后融合相关性、新近度、重要性与历史使用率，最多注入 5 条。
- **Dreaming**：`memory_wiki_dreaming_enabled` 默认开启、24h 节流，独立于默认关闭的 `memoryTidyEnabled`；执行遗忘/归档、退化页清理、确定性重复归并 + LLM 计划归并、时间种子抽检冲突复核（`CONFLICT:` 标注在 frontmatter 之后）。
- **质量护栏**：`sanitizeTranscript()` 段级清洗，拒绝系统提示/工具原始输出/抓取结果/中间推理链/寒暄/一次性临时数值/无教训失败/未确认推断/凭证与敏感信息；`title_key` 与正文近重复判重、覆写保护、TTL 上限；4 小时抽取批次只做一次全库 `sync()`。

原 RAG 知识 Wiki 模式（`WikiBuilder` / `WikiVerifier` / `WikiStore` / `WikiDreamingCoordinator`）保持独立、未受改动。

#### 完成度门反过度拦截（v1.5.21）

为避免判定模型给出 `0.1x` 完成度导致已完成的计划反复打回重跑，内核采用 `A1+B1+B2+C1+C2` 组合：A1 `informationSufficient` 只判材料充分性不混入草稿质量；B1 `informationSignature` 按目标签名识别新信息，无增量即停并忽略分页/数量参数绕过；B2 `finishBlockReason` 区分缺事实、未执行步骤、需用户交互三类打回原因；C1 收尾打回撞上周期 CONSOLIDATE 时延后一次折叠；C2 开放式咨询/建议、列举多候选、技能已加载/执行计划等豁免 `complete` 门。

### 2.1 安全与资源

- Python `code_run` 通过 `sitecustomize` 注入写护栏：`builtins.open` / `io.open` / `os.open` 的写模式只能落在 workspace 内，同时放行 `subprocess` 的 int fd 管道。
- 子进程超时/取消时递归终止进程树（`pgrep -P`），避免 `npx`/shell 留下孤儿；失败时把 stdout/stderr 尾部并入错误，模型能看到真实报错。
- 风险判定覆盖裸 `~`、`/`、`..`、`$HOME`/`${HOME}` 等目标，且不会把 `rm -rf ./` 误判为工作区外操作。
- `web_scan` 首请求与每次重定向都拒绝 loopback/私网/link-local/云元数据地址（SSRF）；响应体上限 8MB、重定向 5 次，任务取消时立即中止下载。
- `web_search` 只请求固定引擎/API 域名，结果跳转的二次解析同样经过私网/非 http(s) 拦截；查询值严格百分号编码，避免用户输入被注入成额外请求参数；单引擎验证码/超时/空包只影响自身，状态行按引擎标注成功、失败或 0 结果。
- MCP stdio 客户端（官方 SDK `Client` + `StdioTransport`）：启动串行化；`shutdown()` 后不会被 `callTool` 复活；进程退出立即断开并使挂起请求失败；服务端 `tools/list_changed` 会同步更新工具注册表与 schema 缓存。
- `AtomicFile` 使用同目录临时文件 + 原子替换，不再「先删旧再 move」。
- 所有 `URLSession`（OpenAI/Web/MCP 之外的 HTTP 工具）在 Agent 关闭或配置切换时 `invalidateAndCancel`。
- MLX 空闲 buffer cache 上限夹在 256MB...2GB（`mlx_cache_limit_mb`，默认 1024MB）；实测 1GB 让 decode 快 5–8%，且仍接近 jina-v3 embedding 的复用 buffer 工作集（约 1.27GB），2GB 不会带来额外提速，只是多留空闲缓存。配置切换时清理模型实例缓存，避免旧权重常驻。卸载/切换路径不再同步调用 `MLX.Memory.clearCache()`，防止与仍在 GPU 线程执行的 `asyncEval` 并发释放 command encoder 导致 SIGSEGV。
- SQLite 事务只在 COMMIT/RELEASE 成功后递减嵌套深度，提交失败也保持深度非负，避免后续事务被误判为 savepoint。
- 流式回复每 50ms 合并一次；内容更新时滚动不再逐帧动画，日志窗口复用同一个 `DateFormatter`，长会话下重绘更稳定。
- LLM 流带 200ms 取消看门狗：服务端静默时用户点「终止」也能立即退出，不必等到请求超时。
- 知识图谱写盘防抖；裁剪只在真正超限时执行，向量缓存按文本去重并分批嵌入；切换 workspace 时释放旧共享实例。

### 2.2 定时任务（Scheduled Tasks）

用户可以直接在对话里说「每天早上 9 点帮我整理昨天的日志」「每 30 分钟检查一次服务状态」，模型会调用 `schedule_task(op="create", prompt=..., time="09:00" 或 every_minutes=30)` 建立任务：

- **规则**：支持四种形态——`every_minutes`（每 1...10080 分钟）、`time`（每天 `HH:mm`）、`weekday` 1...7 + `time`（每周，1=周一）、`date`（`YYYY-MM-DD`）+ `time`（指定日期一次性），以及 `in_minutes` / `in_hours`（从现在起 N 分钟/小时后一次性）。一次性任务执行后自动停用。`prompt` 必须自包含，到点后在没有当前对话的情况下交给 Agent 执行，可调用任意工具（`shell_run` / `code_run` / MCP 外部工具 / `file_tools` / `rag_tools` 等），因此支持「调用外部自定义工具或代码」。
- **持久化**：任务清单写入 `<workspace>/.agent/schedules.json`（`AtomicFile` 原子写，字段容错解码），启动时自动恢复；任务 id、标题、规则、启停状态、上次运行时间与结果摘要一并保存。
- **调度**：`ScheduleRunner` 用单个 `DispatchSourceTimer` 每秒扫描一次（串行队列），到期任务先落盘 `lastRunAt` 再回调，保证同一时间点不会被重复触发；`run_now` 也会先更新运行时间。一次性任务触发后自动停用并在侧栏标记「已完成」。
- **执行与展示**：App 在空闲时执行到期任务，忙时排队（用户消息优先）；执行前在对话内插入「⏰ 定时任务开始执行」系统气泡，结果以助手气泡流式输出。定时任务使用 `Agent.runIsolated`，运行前暂存并清空用户当前计划，结束后恢复，避免无人值守时误续跑用户遗留的步骤。
- **无人值守策略**：执行期间没有人工确认通道——需要确认的高风险工具按任务创建时用户批准的指令自动放行，每次放行都写入日志；`ask_user` 自动跳过。定时任务运行期间禁止再创建/修改/删除定时任务，防止自我调度循环。
- **管理**：右侧「定时任务」面板显示规则、下次执行时间与上次结果，支持启用/停用、立即执行与删除；也可在对话里用 `schedule_task(op="list"/"delete"/"enable"/"disable"/"run_now")` 管理。

已知行为：系统睡眠期间 timer 不触发，唤醒后补跑一次；一次性任务若在应用退出期间到点，会在下次启动时补跑一次并自动停用；不支持 cron / 每月 / 农历表达式。

### 3. RAG 文档解析

| 格式 | 实现 |
| --- | --- |
| PDF（默认 `ovis`） | 先走 PDFKit 文本层：有效字符 ≥ 50 的页面直接提取并清洗为 Markdown；文字页中检测到表格时只裁剪表格区域（300 DPI）→ 归一化 → OvisOCR2 转 Markdown → 拼回原位置；文本层不足的扫描页才整页渲染（200 DPI，最长边 1408）→ OvisOCR2。纯文字且无表格的 PDF 不加载 Ovis。 |
| PDF（可选 `vision`） | 同样先走 PDFKit 文本层（≥ 50）；扫描页 → 统一归一化（缩放/灰度/对比度/锐化/Otsu 二值化）→ Apple Vision `VNRecognizeTextRequest` |
| EPUB（文本） | ZipFoundation 解包 + AEXML 解析 container/OPF/NCX + SwiftSoup 清理 XHTML → Markdown（标题/列表/表格/代码块），保留 TOC 大纲 |
| EPUB（扫描版） | 按 spine/图片顺序提取整页图片 → 统一归一化（缩放/灰度/对比度/锐化/可选 Otsu）→ Apple Vision 或 OvisOCR2 OCR → 按页标记拼接，与 PDF 流程一致 |
| MOBI / AZW3 / PRC（文本） | PDB 容器 + 大端序 PalmDOC/MOBI Header + EXTH 元数据 → PalmDOC/HuffDic 解压 → HTML 文本化 |
| MOBI / AZW3 / PRC（扫描版） | 主判据（短正文 / 多图片 / 多尾 Record / 无 `<text>`）叠加 EPUB 式每图文本密度兜底 → 按 HTML `<img recindex>` 顺序提取图片 Record 与 KF8 ZIP 资源并内容去重 → 必要时 CoreGraphics 拼图 → 与 EPUB 共用的归一化 + Apple Vision / Ovis OCR（每批解码、页标记连续编号、失败显式报错或回退文本）；阅读器窗口用懒加载只保留当前页 ±1 的 CGImage |
| DOCX / XLSX / PPTX | ZipFoundation + AEXML 解析 OOXML：标题/样式/编号/表格（含纵向合并）/页眉页脚/脚注；**嵌入图片（背景图除外）走 Ovis OCR 转 Markdown 并放回图片原位置**，无模型时退回替代文本；XLSX 保留公式与缓存值、共享字符串空格、合并单元格、日期秒数；PPTX 输出图片/图表文本与备注，按 presentation.xml 定序 |
| HTML | SwiftSoup 提取标题/列表/表格并转 Markdown |
| TXT / MD / CSV / JSON | 原生解析并清洗；CSV 转 Markdown 表格；JSON/JSONL 包成 ```` ```json ```` 代码围栏；支持 UTF-8/UTF-16 BOM 与 GB18030 |

MOBI / AZW3 进阶能力：支持 Mobipocket DRM V1（内置 reader key）与 V2（PID + voucher/cookie，`MobiParser(config:drmPID:)` 传入 PID，以 voucher 能否解出主密钥为权威判断）；KF8 依据 EXTH 121 分界并按 FDST 切出 HTML/CSS/SVG 多 flow，资源 ZIP 头按小端解析并用系统 zlib 直接解压；INDX → TAGX / IDXT / CNCX 解析真实目录（tag 3 标题、tag 1 位置、tag 4 层级），词典 orth 词条走 ORDT2 码点表（含连字与代理对）解码、infl V2 规则按字节级虚拟机执行，产出 `dictionary_mark_count` / `dictionary_marks` 元数据；JPEG/PNG/GIF/BMP/TIFF 大图可跨多个 Record 合并直至 EOI/IEND。以上均用 `tools/libmobi/tests/samples` 的真实书验证（DRM V1/V2、FDST、NCX、词典标记）。

PDF 文本层对所有引擎共用一套有界提取（`PDFTextExtractor`）：图片 XObject 达到 16 的页面不再调用 `PDFPage.string`，改用 `CGPDFScanner` 按字体 + ToUnicode + 文本状态逐操作符提取，避开 CoreGraphics 文本行布局在图文混排页的病态空白区域分析（实测 383 页、319MB 的 PDF 中，第 18 页 392 张图会让单页内存涨到 42GB 且长时间不返回）；扫描器输出为空时自然进入 OCR，绝不回退 PDFKit。低图片页继续走 PDFKit，保留成熟的阅读顺序与分段行为；简单字体固定按单字节码解码，只有 Type0 使用 ToUnicode 的 codespace 宽度。此外针对带特殊 APP13/Exif 段、CoreGraphics 拒绝解码的扫描版 PDF（整页渲染可能全白），`CPDFShim` 在渲染结果被判定为近空白且页面含内嵌图片 XObject 时，自动回退到内嵌 JPEG 流级提取，避免全书被误判为空白页。

统一清洗（`DocumentCleaner`）会先暂存围栏代码块与行内代码（占位符使用私用区字符，不会被控制字符归一化破坏），再处理 Ovis OCR 输出的 HTML `<table>`：简单表格转成 GFM Markdown（兼容缺失闭合标签、`<br>`），而含 `colspan`/`rowspan` 合并单元格、嵌套表格、`caption`、多行表头或单元格内列表/图片/公式等无法无损表达的复杂表格会保留原始 HTML `<table>`，避免信息丢失。之后才清理标签/实体/噪声。HTML 解码会把 `&amp;`、`&nbsp;`、`&hellip;` 等还原为实际字符，而不是统一替换成空格；块级标签保留段落换行，内联标签直接删除；脚本/样式/SVG/iframe 等容器整块移除，属性与 CSS 残片单独清理。自动识别 Markdown 后，标题、列表、引用、链接、表格、分隔线、代码块与缩进都会被保留，纯文本则把链接压成文字并去掉 URL/邮箱。Unicode 层会删除 NBSP/零宽字符/软连字符/BOM/替换字符（U+FFFD）/变体选择符/私用区/非字符与孤立组合符；合并汉字之间的 OCR 空格（「新 中 新」→「新中新」）；把 `......` 归一为 `……`、压缩重复中文标点；连续装饰符号与符号密度过高的噪声行会丢弃，连续重复行只保留一条。中文硬换行在两侧都是 CJK 时不补空格；纯数字行只在页首/页尾 3 行内视为页码，正文中的年份/编号不会被误删。最后做密度压缩：去掉行尾空格，页标记、连续列表项、表格行、引用行之间不保留空行；短 OCR 行直接合并，长段落之间保留一个空行；标题、代码块与保留的 HTML 表格前后保留结构分隔。实测一本 2101 行的 OCR Markdown 从 1050 个空行压到 47 个。清洗规则变化会使 `pipeline_version` 递增，下一次同步会重建旧文件的索引。

`rag_pdf_engine` 与 `rag_epub_ocr_engine` 接受 `ovis` / `vision` / `hybrid`；旧配置中的 `docling` / `marker` 等未知值统一归一化为 `vision`（默认先走 Apple Vision，避免旧值把 OCR 默默带回纯 Ovis 路径）。`hybrid` 是 PDF 的推荐模式：扫描页按 8 页一批渲染，批内非表格页并发走 Apple Vision OCR（跨文件总量受全局信号量限制到 CPU 核心数），只有检测到表格线框或 Vision 文本过少的页面才串行交给 OvisOCR2 保留表格结构；纯文本页仍走 PDFKit 文本层，文本页中的表格继续交给 Ovis。文件级由 `rag_ingest_concurrency` 控制（默认 6、上限 6）；纯 `ovis` 模式默认创建两个 Ovis 实例，实际 OCR 并发为 2；`hybrid` 的 Vision 页可随文件 worker 并行。扫描版 EPUB 默认使用 `vision`（无需额外模型），选择 `ovis` 时需要可用的 OvisOCR2 权重；两条路径都会先做同一套图像归一化，`rag_ocr_preprocess` / `rag_ocr_binarize` 可分别关闭归一化与二值化。

OvisOCR2 的 MLX 权重使用 `model_type=qwen3_5`（Qwen3.5-0.8B 后训练），可直接复用 mlx-swift-lm 的 Qwen3.5 VLM 实现；真正未注册的 Ovis2 架构会明确报错。

### 4. 切片

`TextChunker` 使用 Apple **NaturalLanguage**（`NLTokenizer`）完成句子与词级切分：

1. 结构切片：按 Markdown / 中文章节 / 编号标题切分章节；
2. 语义切片：模型由 `rag_semantic_model` 配置，`blink`（默认，`blink-multilingual-64M-onnx-int8` 单文件 ONNX int8）或 `potion`（`potion-multilingual-128M` int4 ONNX），两者均为纯 CPU 静态词向量、无 512 token 位置上限；相邻句余弦在相似度低谷处断开，模型不可用时退化为词重叠。blink 相邻句相似度整体更低，阈值下限 0.05；potion 阈值下限 0.15。模型切换进入切片签名，会触发逐文件重建；
3. 递归回退：段落 → 换行 → 句号 → 空格 → token 窗口，严格遵守 token 预算；
4. 同章节短片段合并：低于 `chunk_size × 7/8` 的相邻片段顺序合并（不超预算、不跨「第X章 / Chapter / Part」），避免语义低谷或 PDF 页尾各自成为一两百字的小片；
5. 块间按 token 数添加 overlap（计入总预算）。

默认 `chunk_size=800 token`、`overlap=80 token`（10%，含在 800 内）。同步时优先用模型自带 `tokenizer.json` 做精确计数（不含特殊 token），分词器不可用时退回标定过的保守估算器（`EmbeddingTokenEstimator`）：纯中文约 1 字 ≈ 1 token，中英混排约 1.8 字符/token，英文约 3.5 字符/token；因此 800 token 大致对应 800 字中文或 1000–1400 字混排。默认 jina-embeddings-v5（与 jina-v3 一样）声明窗口为 8192 token，但 embedding 推理前会统一压到 1024 token，默认 800 token 的切片完整计算、不会被截断；若把切片大小调到超过推理输入上限（1024 token，或改用 bge 等更小的 512 窗口模型），同步时会自动压到该上限，overlap 同步压到上限的 10%，设置面板会显示「实际生效：N token」。所有切分路径都在句子结束处断开；旧配置里的默认 500/50 会在加载时自动迁移到 800/80，自定义组合保持不变。

切片参数（大小 / overlap / 语义切片开关）只有设置面板一个来源，控件排在「RAG模式配置 → 向量检索模式」的 Embedding 行里（模型类型 / 本地路径之后）；极速检索模式与决策判定模式各自的切片见下文对应章节：切片环节统一读 `RAGEngine.resolvedChunkingOptions`，检索呈现的单条上限取 `max(配置值, 切片 token × 1.5 + 64)`（不再固定 1500 字符截短），而切片参数、embedding 后端与目录都进 manifest 的 ingest 签名，改任一项都会逐文件重建；「加载主/辅助模型」按钮在白名单（仅 LLM 参数）之外的配置有变化时会走完整 `applyConfig` 重建 Agent 与 RAGEngine，不会出现面板改了切片、运行时仍按旧快照切片。中途停止后已完成的文件保留，下次从剩余文件继续。

重排序开关、TopN、候选池与阈值都在 Reranker 行（模型类型 / 本地路径之后）：`rag_rerank_enabled` 默认开启，`rag_rerank_top_n` 默认 3（1...20）决定重排序后保留的结果数量，`rag_rerank_threshold` 默认 0.45（0...1，面板「阈值」）控制分数过滤下限——候选池按 `max(调用方 top_k, TopN) × rag_rerank_candidate_multiplier` 取（倍数默认 3，1...5，面板「候选池」），reranker 重新打分、按 `rag_rerank_threshold` 过滤后只返回分数最高的 TopN 条；`rag_rerank_timeout_seconds`（默认 5s，0 = 不限制）是 rerank 的墙钟超时，超时会取消模型调用并明确回退 RRF 排序，降级路径最多返回 RRF 前 3 条；关闭重排序时仍按调用方的 `top_k` 返回。

多文件同步默认使用 6 个 worker（`rag_ingest_concurrency`，1...6）：解析/OCR 与其它文件的切片、embedding、入库流水线重叠。embedding 仍由共享调度器串行进入模型，子批从 `rag_embedding_initial_batch` 开始（默认 16，运行时夹到 [下限, 上限]），按 `rag_embedding_batch_step` 步进（默认 2，1...16），范围由 `rag_embedding_min_batch`（默认 2，2...64）到 `rag_embedding_max_batch`（默认 32，2...256）；每 `rag_embedding_probe_batches` 批（默认 2）或 `rag_embedding_probe_seconds` 秒（默认 2）根据吞吐和进程内存自动上探/下探，进程 footprint 超过 `rag_embedding_memory_limit_mb`（默认 6144MB）立即下调；吞吐变化小于 `rag_embedding_throughput_tolerance`（默认 0.03 = ±3%）视为测量噪声，不调整。实测 bge 477 token 长块在 batch 4–16 已到吞吐平台，默认 32 兼顾短块；同 batch 重复测量的噪声可达 ±20%，需要更稳时可把容差调到 0.08–0.10。这 8 个子批参数都可在设置窗口「知识同步配置」的高级区同一行调整（顺序：下限、上限、步进、启动预设、探测批次、探测窗口、内存阈值、吞吐容差）。日志只保留每本书的开始、每分钟进度和完成汇总（含各阶段耗时与最终子批大小）。

### 5. SQLite + sqlite-vec 存储

`VectorStore` 的设计约束：

- **主表与向量表分离**：`chunks` 存正文/元数据，`chunk_vectors`（vec0）只存向量；
- **单事务写入**：FTS 预分词在写锁外按批并行完成，`chunks` + `chunks_fts` + `chunk_vectors` 在同一 `BEGIN IMMEDIATE` 事务内写入，失败整体回滚；
- **单事务删除**：先取 rowid，再按批删除三张表，仍在同一事务内；
- **两段式 KNN**：先查 `chunk_vectors` 拿 rowid，再回 `chunks` 按 rowid 取正文，绝不 JOIN 虚拟表；
- **过滤**：不依赖虚拟表过滤，统一 over-fetch 后在第二阶段过滤；定向检索自动放大召回；
- **混合检索**：FTS5（预分词，含 CJK bigram） + 向量，RRF 融合；
- **向量元素类型**：`rag_vector_element_type` 支持 int8（默认）/ fp32 / fp16 / bin；典型体积为 128 维 int8 128B/行（jina-v5 默认）、128 维 fp16 256B/行、256 维 bin 32B/行（汉明距离）。int8 用对称量化 `round(x×127)`，入库与查询都包 `vec_int8(?)`；fp16 是真正的 IEEE 754 half（每维 2 字节），因 sqlite-vec 0.1.9 没有 fp16 列类型，改用普通表存储 + 精确余弦扫描（`vector_backend=sqlite-exact`），ANN 索引仍可用（构建时解码为 Float 再量化）；bin 用符号位 + LSB-first 位图，查询包 `vec_bit(?)`。jina-v5 与其它模型一样使用用户配置的元素类型，不再强制 int8；`RAGEngine.effectiveVectorElementType` 仅在 provider 通过 `EmbeddingVectorElementConstraining` 声明硬约束时才覆盖（当前内置模型均无约束）；
- **二值粗筛**：独立 `chunk_vectors_bin`（vec0 `bit[N]`，固定汉明距离，不能写 `distance_metric`），rowid 与 `chunks` 严格一致；签名取 `x > 0` 的符号位、LSB-first 打包，位宽按模型原生维补齐到 8 的倍数，jina-v5 从截断前原生 768 维生成。查询先用汉明 KNN 取 top N（`rag_binary_coarse_candidates`，默认 200，50...1000，实际不低于 RRF 内层候选数且不超过 4096），再按 rowid 读主向量做余弦精排，最后与 FTS5 BM25 做 RRF 融合。二值可用时取代 ANN 召回；开关关闭、覆盖率不足、签名长度不符、provider 不支持、sqlite-vec 不可用、主类型 bin 或定向检索时完整回退原流程。bin 表是派生数据，维度/来源/量化版本变化时直接 DROP 重建；覆盖率用 `binary_rows` / `chunks_count` 计数器 O(1) 计算，不执行 `COUNT(*)`，相关 meta 不进入主索引指纹，开关或截断维变化不会触发主库重建。
- **Matryoshka**：默认 `rag_matryoshka=auto`（nomic / jina-v3 / jina-v5 启用），截断维由 `rag_matryoshka_dim` 指定（默认 128）。jina-v5 只接受模型声明的 32 / 64 / 128 / 256 / 512 / 768，由 provider 内部按配置维截断并重新归一化，`MatryoshkaEmbedding.wrap` 直接放行，不会二次截断；nomic / jina-v3 先截断，**强制重新归一化**，再按生效元素类型量化入库；查询侧执行完全相同的变换。关闭 Matryoshka 时 jina-v5 输出原生 768 维，其它模型不截断；
- sqlite-vec 静态编入进程（`SQLITE_CORE` 模式），无需安装扩展；若初始化失败则显式退化为精确余弦扫描，并在 `rag_tools(op="status")` 中标注。

向量维度、元素类型与索引指纹（`embedding.identifier | dimension | matryoshkaDim | elementType`）写入 `meta`。配置变化时不再自动清空旧索引：非空库标记待重建，向量检索暂停、同步拒绝写入、全文检索仍可用，用户在设置面板执行「重建向量库」后才清空并按当前配置全量重新同步；空库直接采纳新配置。若向量库被删除但 manifest 残留，同步会自动识别并全量重建。空库遇到首次推理才发现的真实维度时会按实际输出维度重建。

检索走只读 WAL 快照：向量候选在写入锁内取，FTS 与主表 hydrate 在同一读事务内完成，写入/删除在快照外可并发提交，不再整段持锁；FTS 与向量两路各自 over-fetch。解析引擎、OCR 模型、切片参数或 embedding 模型变化会按文件写入 ingest 签名：下一次同步只重建签名不一致的文件，已完成的文件不会重复解析。每个文件入库后立即落盘 manifest，用户中途「停止同步」或进程退出后，下次同步直接从剩余未完成文件继续。单个文件变更后解析失败会清掉它的旧索引并在下次重试。

manifest 条目同时记录 `chunkCount` 与 `complete`：增量跳过前会校验库内该来源的实际切片数、Markdown 缓存是否存在；数量不一致、旧版条目缺少完成标记、或有失败页的文件都会重新处理，不再出现「实际没完成却被跳过」的情况。有 OCR 失败页的文件仍保留已成功内容，但标记为未完整完成，下次同步自动重试。

同步开始会先按「文件大小 + 采样指纹」分组，同一本书放在不同目录时只解析一个代表文件；只有大小相同的文件才计算采样指纹，避免对绝大多数唯一文件做无谓读取。同步完成后按清洗正文的 `content_hash` 再做一次全局去重，保留一个来源，删除其余来源的切片、摘要与 Markdown 缓存。被清理的正文副本会写 manifest tombstone（`duplicateOf`），后续增量直接跳过，不会每轮重复解析。知识库根目录统一用 `realpath` 规范化，避免 `/var` 与 `/private/var` 等 firmlink 导致相对路径和 manifest 键不一致。

知识同步配置区的「向量去重」可随时手动排查向量库：按切片正文 SHA256 分组，每组只保留入库时间最早的一份，单事务删除重复的 `chunks` / `chunks_fts` / `chunk_vectors`；整篇被清空的来源写 `duplicateOf` tombstone 并删除 documents/Markdown 缓存，后续增量同步直接跳过，避免重复向量继续制造检索噪声。去重期间与同步、模型加载/卸载、对话发送互斥，结束后自动刷新 RAG 统计。

向量回填与参考索引另有 `VectorBackfillTests`（文本先行入库/FTS 立即可搜、pending 重启续做、决策模式补扫、**完备标记落盘与命中跳扫、入队写入保留标记、pending 期间不重复全扫、重建清标记**）与 `ReferenceIndexDiscoveryTests`（完整分区识别/残缺目录跳过、拷机索引脱离源路径检索、Agent 联合检索归因、导入不写用户配置且不影响既有分区）。

### 5.1 极速检索模式（ColBERT 多向量大分片）

配置中 `rag_mode="colbert"`（设置窗口「RAG模式配置」选「极速检索模式」，兼容旧键 `colbert_reader_enabled`）后，解析之后的**切片、embedding、入库、检索、精排**整条链路被 ColBERT 多向量检索旁路接管，与普通 embedding / 向量库**完全解耦**：

| 环节 | 向量检索模式 | 极速检索模式（ColBERT） |
| --- | --- | --- |
| 切片 | `TextChunker` 800/80 token 结构 + 语义切片 | 章节结构 + 语义切片（共用 blink/potion 可配置语义模型，默认 3000 字、下限 2500 字，目录优先、小节不切散） |
| 编码 | jina-v5 单向量 + Matryoshka 128 维 int8 | jina-colbert-v2 多向量（每 token 一个向量）+ 残差量化 |
| 存储 | `rag_data/<kb>/index.sqlite` | 独立 `rag_data/<kb>/colbert.db`（与普通库互不干扰），元数据/摘要仍写 `index.sqlite` |
| 召回 | 向量 + FTS + RRF → reranker | 簇心粗筛（vec0）→ 残差 MaxSim 精排，可叠加 ANN 索引 |
| 上下文 | top-1 切片进模型上下文 | 得分最高的 1 条大分片进上下文供 LLM 总结，其余分片作为引用气泡点开阅读 |
| 异步 | 正文先入库、embedding 后台补齐 | 正文先入库、ColBERT 编码后台补齐 |

- 模型默认 `arlenecc/jina-colbert-v2-64-onnx-int8`（`colbert_model`），clean 版首次使用时经 hf-mirror 断点续传下载到 `<workspace>/models`，之后常驻复用；`colbert_quant_bits`（2/4，默认 4）、`colbert_coarse_candidates`（默认 50）、`colbert_top_n`（默认 3）、`colbert_use_ann`（默认开）、`colbert_length_norm`（MaxSim 长度归一化，默认关，配置面板可开启对比效果）、`colbert_query_prune`（查询侧 token 轻量剪枝，默认开：只丢标点/空白/核心功能词，保留疑问词与形容词；选「不剪枝」则查询侧 token 全保留）可调。
- **切片与普通 RAG 共用语义模型**：`Chunker` 先按 Markdown/章节结构聚合，再在相邻文本块余弦低谷处断开；相似度由上层注入的 `SemanticSimilarity.make(config:)` 提供，按 `rag_semantic_model` 使用 blink（默认）或 potion，模型不可用时自动回退词重叠相似度。切片边界始终落在句子/表格/代码块等原子边界上，**目标 3000 字、下限 2500 字、1% 重叠**，优先按章节/小节目录结构切分，小节不被跨节搬句子切散。
- **异步编码**：同步时正文先写 `colbert.db` 的 document + FTS 并入 `pending_colbert` 队列（文本入库即完成同步、软件立即可用），ColBERT 编码由后台服务分批补齐；进度落库、App 重启续做，失败项 2 秒退避重试、不饿死后续切片。回填期间 BM25 仍可召回全部正文，向量路只召回已编码切片；配置区显示编码完备状态与「补做向量」按钮。
- **与普通 embedding 解耦**：该模式下 `RAGEngine.ingest` 不要求 embedding 模型可用，普通向量库打不开也只记日志、不中断同步；不创建 embedding 调度器、不校验向量库重建闸门、不按 embedding 窗口收口切片。`makeIngestSignature` 只记录 ColBERT 模型与量化配置，因此调整普通 embedding 后端、元素类型、Matryoshka 维度、切片大小都不会触发 ColBERT 库重建。预加载只加载 ColBERT 模型；ANN 自动构建改走 ColBERT 索引；知识图谱增量抽取得以跳过。
- **引用来源**：`colbert.db` 的 `document.source` 记录入库时的文件相对路径，气泡上的「来源」是文件名，「章节」是切片所在标题；旧库缺少该列时会自动补列并回退到标题。
- **文档元数据一致**：目录/章节摘要/全书摘要统一存 `index.sqlite`，极速入库同时登记 `documents` 元数据；文档列表、`rag_outline`、`get_document` 与「遗忘文档」行为与普通模式一致；旧 colbert 库没有登记时自动回退 manifest 的文档名/路径/Markdown 缓存。删除文档不依赖普通 embedding 模型。
- **manifest 分组**：极速用独立 `manifest-colbert.json`，向量/决策共用 `manifest.json`；模式切换互不触发全量重建，只有源目录切换才重建、内容变化走增量。重建向量库按钮按当前模式清对库（极速清 colbert.db、向量/决策清 index.sqlite）。
- **检索引导与外部服务**：返回模型的上下文是「已召回 N 条、请引导用户点击引用气泡」的引导语，避免模型在空上下文上声称没找到或编造内容；RAG MCP 服务在启用该模式时直接返回切片原文；`source` 参数同样参与过滤。
- **可中途停止**：每片编码前检查取消标志；入库采用分批「事务外编码 → 短事务写入」，写锁窗口毫秒级，中断时已写批保留（manifest 未标记完成，下次同步自动重做该文件，最终一致）。
- **验证工具** `RAGBenchmark`：对同一语料分别用两种链路入库并逐条检索，输出 hit@1 / hit@k / MRR 与平均、中位查询耗时，报告写入 `<workspace>/benchmark_report.json`：

```bash
swift run RAGBenchmark --corpus <语料目录> --topk 3
# 验证解耦：把普通 embedding 配置成不可用，极速检索模式仍应正常入库与检索
swift run RAGBenchmark --corpus <语料目录> --no-embedding
```

三文档冒烟语料实测：两种链路均 6/6 命中（hit@1 100%、MRR 1.0），普通 RAG 平均约 456ms（含 reranker），检索阅读约 123ms；`--no-embedding` 下普通 RAG 明确报错且不崩溃，检索阅读仍 6/6 命中。

**性能与进度**：ColBERT 模型（`model_int8.onnx` 约 560MB）只在启用该模式后首次同步时下载，网络慢时可能需要数十分钟，日志会按 30 秒输出下载进度。入库按 300 token 分段批量编码（tokenizer 自带 300 token 截断，必须先分段，否则切片尾部正文不会参与检索）；一本约 26 万字的书在 8 核 Apple Silicon 上实测约 9 分钟（约 300 GFLOPS 有效算力），日志每 30 秒输出 `[colbert] 编码 x/y 分片`。首次全量同步大知识库请预留相应时间，后续增量同步只处理变化文件。

### 5.2 决策判定模式（BM25 粗筛 + 模型判定）

配置中 `rag_mode="decision"`（设置窗口选「决策判定模式」）后，检索链路改为：

1. **BM25 粗筛**：从 `index.sqlite` 的 `chunks` / FTS 表用 FTS5 BM25 召回前 `decision_coarse_candidates` 条原文切片（默认 50，可选 20/50/100；`source` 参与定向过滤）。只用 FTS，不依赖 embedding；
2. **核心句抽取**：对每条切片用字符级 3-gram BM25（N-gram 滑窗 3、K1=1.6、b=0.4，把切片内句子当语料、query 当查询）打分，取分数最高的 `decision_core_sentence_count` 句（3/5，默认 3）按原文顺序拼成该切片的核心句，代表整片参与判定；关闭「使用核心句判定」时用完整正文；
3. **模型判定**：PKU-KCL-Meteor-0.8B（Qwen3.5 backbone + readout head）逐片判定相关性——取 prompt 最后位置的 hidden 与 readout 前两行（false/true）点积、稳定 softmax 取 true 概率；VLM 加载、`batch=8` 右 padding 批量前向（实测 50 片从 50 次前向降到 7 批，批量与逐条 Top3 一致），单批失败降级逐条；正文特殊 token 转义防止注入模板；
4. **返回**：按判定分降序取 TopN（`decision_topN` 3/5/10，默认 5；与调用方 `top_k` 取较大者），同分按 BM25 原始名次稳定排序；构造 citations（top-1 进上下文、其余作气泡），带端到端超时保护。

- **不依赖 embedding**：同步用「仅元数据」store 写 chunks + FTS（`addTextsOnly(enqueuePending:false)`，不算向量），检索走 FTS，摘要用 metadata store，知识图谱在本模式跳过（其向量化强依赖 embedding）；只装决策模型、不装 embedding 也能完整使用。
- **与向量模式共用切片**：复用向量模式的 `TextChunker` 800/80 token 切片与 `index.sqlite` chunks 表、共享 `manifest.json`；两模式间切换不触发重建，切回向量模式时 `enqueueMissingVectors()` 自动把决策期间欠下的向量入队补齐。
- **模型后端**：配置提供 MLX-LM / MLX-VLM / GGUF 下拉，当前实现统一走 MLX-VLM 加载（只有它能正确加载该 Qwen3.5-VL 模型并取得 hidden），选其它项界面会提示并回退。
- **端到端验证**：`DecisionModeE2E`（门控真实模型）跑通「2 文档同步 → 合同问句检索 → Top1 命中合同文档」全链路。

### 5.3 回填完备标记与参考索引分区（v1.5.11 / v1.5.12）

`VectorStore` 在 `meta` 中持久化 `vector_backfill_complete`，签名 = `v1 | 索引指纹 | chunks_count | 二值位宽/来源/版本/行数`，全部 O(1) 可读。语义是「全库不存在有正文却既无向量、也不在 pending 的切片」，不等价于「pending 为空」——pending 里的项由后台按队列消费，无需每次空闲再全表重扫。命中签名时 `enqueueMissingVectors(limit:force:)` 直接返回 0；`force: true`（用户手动「补做向量」）绕过标记真扫一遍。查询失败、发现缺口、配置重建/清空、决策模式不入队写入都会清标记；常规入队写入保留并重写签名（切片数变了）。大库的全表扫描需数分钟且全程持有 `store.lock`，该标记同时保护启动、同步收尾和 UI 状态/检索不被堵住。

`ReferenceIndexRegistry` 持有自动发现的分区引擎（与 `config.knowledgeZones` 完全分离），`Agent.allSearchZones()` = 用户挂载分区 + 参考分区，引擎查找参考优先；参考分区不参与 `ingest` / `kickAllRAGBackfills` / 图谱与 Wiki 汇总，只在 `close()` / 终止时释放。`AppModel.scheduleReferenceIndexScan()` 首轮立即执行、之后每 15 秒轮询（非首轮受 `canStartIdleWork` 门控），按 `ragDir` 差异整体替换引擎、保留未变化实例，避免轮询期间关闭正在检索的库。

### 5.4 Shimmer 稀疏检索（可选通道）

`rag_shimmer_enabled` 默认 `false`，开启后新增一条**完全离线**的稀疏检索通道，供后续应用内离线检索/证据检索调用；它不进入默认 `RAGEngine.search()`，也不会改变现有 FTS5 BM25、向量 RRF、rerank、wiki/decision/ColBERT 路径。

- **模型**：`shimmer-multilingual` 的 ONNX int8 导出，来自 `arlenecc/shimmer-multilingual-onnx-int8`，只下载 `model.onnx` + `tokenizer.json` + 小 JSON。模型目录按 `rag_shimmer_model_path` → `BASE_AGENT_SHIMMER_MODEL` → 应用 models 目录 → 配置目录解析；显式路径同时是下载落点。除 RAG 稀疏索引外，技能静态混合检索（`SkillStaticStore`）也依赖它；`SkillStaticModelDownloader` 在 skill tool 首次使用时按 `auto_download_missing_models` 按需补齐 blink/shimmer，并与 App 启动下载共享 `HFModelDownloader` 的文件级单飞，不会重复写同一个 `.part`。
- **非对称编码**：`encodeQuery` 与 `encodeDocument` 分别走 ONNX `mode=0/1`；文档向量按 rowid 写入同一 `index.sqlite` 的 `chunk_shimmer_vectors` 表（indices/values 两个 little-endian blob），查询时读入文档向量做稀疏点积。打分是 dot，不是 cosine。
- **调用**：`RAGEngine.rebuildShimmerIndex()` 显式构建/刷新索引，`RAGEngine.shimmerSearch(query:topK:sourceContains:)` 检索并返回 hydrate 后的 `SearchHit`（score 为稀疏点积）；`shimmerIndexedCount()` / `clearShimmerIndex()` 用于状态与清理。索引构建是显式操作，不在 ingest 时隐式增加成本。
- **性能与边界**：726 块真实索引上，ONNX query 编码约 1.2ms，全库点积约 2.8ms（100/300/726 块分别 0.39/1.11/2.75ms），完整查询约 6.6ms；FTS5 BM25 同语料约 0.96ms。当前实现是全库线性扫描，小规模知识库足够；大语料后续可在不改变 API 的前提下替换为稀疏倒排索引/ANN。索引缓存仅 ≤20000 块时驻留内存，更大语料每次从 SQLite 读取；只读索引可检索，但重建/清理会明确拒绝。
- **效果参考**：同一 726 块真实索引、10 条人工标注自然问句，shimmer 相比 FTS5 BM25：Recall@1 9/10 vs 8/10，MRR@10 0.950 vs 0.883，nDCG@10 0.963 vs 0.913，Top-3/Top-10 均 10/10；说明改写型 query 排序更稳，但速度低于倒排索引 BM25。

### 6. 本地模型

- LLM / VLM：**mlx-swift-lm**（`MLXLLM` / `MLXLMCommon` / `MLXVLM`）、**llama.cpp C API**（GGUF）与 **onnxruntime-swift**（ONNX）。
  - MLX-LM / MLX-VLM：原生内存内推理；
  - GGUF：`LlamaCppLLMService` / `LlamaCppVLMService` 在进程内直接加载权重（Metal GPU offload、Jinja chat template、工具调用、mtmd 多模态），不启动 `llama-server`；Embedding 使用 pooled embedding，Reranker 要求 RANK pooling；
  - ONNX LLM：`ONNXLLMService` 用 onnxruntime-swift 直接运行 decoder 图（`input_ids` / `attention_mask` / `position_ids` + `past_key_values`），支持流式生成与工具调用；ONNX VLM 因缺少通用图适配暂未接入，会明确报错而不是回退 Python。
  - **Spark-X2.6（自定义架构 `model_type=spark2_5`）**：mlx-swift-lm 内置表没有该架构，应用内 `Sources/BaseAgentCore/Local/SparkModel.swift` 手写配置解码与计算图（headwise sigmoid 输出门、逐层双 RoPE、sliding(512)/full 混合注意力、GEGLU MLP、tied 量化 embedding），并在 `LLMLoadState.container` 加载前注册 `LLMTypeRegistry.shared`。配置窗口把主模型类型选 **MLX-LM**、路径直接填模型目录（如 `/Volumes/SSD/Spark-X2.6-4B-MLX-4bit`）即可。chat template 的 `tojson(separators=(...))` 是 HF Jinja 语法、`swift-jinja` 不支持，`ChatTemplateCompatibility` 会在加载 tokenizer 时自动去掉该关键字参数（仅影响 JSON 空白）；工具调用由 `tokenizer_config.json` 的 `tool_parser_type=glm47` 映射到 `.glm4` 解析，应用侧文本兜底额外兼容零参数的 `<tool_call>name</tool_call>`（上游 `GLM4ToolCallParser` 要求至少一个 `<arg_key>`）。4bit 权重真机验证：加载约 8–11s、thinking 模式工具调用参数正确、跨轮 `token-reuse` 生效。
  - **Spark-X2.6 GGUF**：`/Volumes/SSD/gguf/Spark-X2.6-4B.i1-Q4_K_M.gguf` 这类单文件由 `GGUFFileResolver` 直接解析，llama.cpp b11815 原生识别 `general.architecture=spark2_5`（sliding/full 混合注意力），配置窗口把主模型类型选 **GGUF**、路径填该 `.gguf` 即可。GGUF 元数据内的 `tokenizer.chat_template` 同样含 `tojson(separators=...)`，`LlamaCppModel` 加载时复用 `ChatTemplateCompatibility.strippingSeparators`；工具调用走 GGUF / ONNX / MLX 共用的 `LocalToolCallParser.glm4Payload`（GLM47 `<arg_key>/<arg_value>`，含零参数形式）。真机验证：加载生成、thinking 流式切分、工具调用参数、跨轮 `seq_rm` trim、FA + q8_0 KV、warmup 全流程均通过。
- Embedding / Reranker：**onnxruntime-swift**（`OnnxRuntimeBindings`）+ `onnxruntime-swift-package-manager`，或 **mlx-swift-lm** 的 `MLXEmbedders` / `MLXRerankers`，或 GGUF（llama.cpp pooled embedding / RANK pooling）。类型支持 ONNX / FastEmbed / MLX / GGUF。
  - jina-embeddings-v5-text-nano（默认）：MLX int4 与可选 ONNX int8 都不在通用工厂中。`JinaV5MLXModel` 直接读取 `model.safetensors`（兼容 `weights.safetensors`）推理 EuroBERT-210M（双向 attention + last-token pooling）；ONNX 图内完成 last-token + L2。两类后端按 `rag_matryoshka_dim`（默认 128，六档 32 / 64 / 128 / 256 / 512 / 768）截断、**重新 L2 归一化**，元素类型由用户配置（默认 int8，可选 fp32 / fp16 / bin）；文档切片前缀 `Document: `，检索查询前缀 `Query: `（provider 内部只加一次）；provider 内部完成截断，Matryoshka 不再包装；关闭 Matryoshka 时输出原生 768 维。
    二值签名始终取截断前的原生 768 维，与主向量共用同一次前向。
  - jina-embeddings-v3：MLX unified 权重（RoPE + task LoRA）不在 `MLXEmbedders` 默认工厂中，由 `JinaV3MLXModel` 直接读取 `weights.safetensors` 推理；ONNX 单文件用标量 `task_id` 选择任务。两类后端统一加 `passage: ` / `query: ` 前缀，文档切片用 `retrieval.passage`（task_id=1），检索用 `retrieval.query`（task_id=0）。
  - **静态句向量模型**：语义分片用 blink（默认）或 potion，由 `rag_semantic_model` 选择，均从 HF 自动下载；shimmer 是稀疏检索模型（非密集 embedding），在 `rag_shimmer_enabled=true` 或静态向量模式时进入启动下载清单，且技能静态检索首次使用时也会按需补齐。`ShimmerSparseEmbedding` 内置与 `tokenizer.json` 对齐的 WordPiece 分词与 token 去重计数，query/document 非对称编码共用同一 ONNX 图；`ShimmerSparseRetriever` 负责稀疏索引持久化与检索，`SkillStaticStore` 负责技能索引的 blink + shimmer 混合检索。
  - **输入上限 1024 token**：模型声明窗口（jina-v5 / jina-v3 8192、GGUF 2048）远大于默认 800 token 的切片，所有本地 embedding 后端在推理前都统一压到 1024 token（含特殊 token；模型窗口更小时按更小值），切片收口也读同一上限，避免为用不到的窗口容量做无效计算。
- Tokenizer：**swift-transformers** 的 `Tokenizers` 模块，读取模型目录内 `tokenizer.json`。
- OpenAI 兼容 SSE 按事件边界聚合多行 `data:`（服务端把 JSON 拆成多行时不会丢增量），并忽略注释/心跳行。
- 本地 MLX 的 `maxTokens` 会按「contextWindow - prompt 估算」动态收紧；文本兜底工具调用只接受本次请求声明过的工具名。
- **跨轮 KV cache 复用**：首轮完整 prefill 后保留 raw `[KVCache]` 与 `LMOutput.State`；后续轮次只把新增的 user/tool 消息追加进缓存（已生成的 assistant 文本本就在缓存里），不会每轮重算上万 token 的历史。tool 结果会改写成 `<tool_response>` 包裹的 user 消息再渲染，保证只渲染增量时与完整 prompt 逐 token 对齐（否则会漏掉 `<|im_start|>user` 头，上下文错位导致输出异常）。Qwen3.5 的 Mamba/GDN 缓存不可裁剪，因此采用 append-only；当累计 token 接近上下文上限时回退为一次完整重建。历史折叠/回滚、换模型、清空对话（`Agent.reset`）、调用失败或取消都会清空缓存，下一轮自动重建。
- **加载后预热**：主模型加载成功后，立即用稳定的 `BASE_SYSTEM_PROMPT` + 当前工具清单渲染出不带 generation prompt 的 system 前缀（当前约 4700 tokens），只做 prefill 并保留 cache/state。首次正式请求只需追加 user 增量（实测 `cached=4736 delta=216`），不再等整段 prompt 重算。预热前会先等待 MCP 连接完成；工具清单变化时按 `tools` 指纹自动重建，不会带错前缀。GGUF 后端同样会预热 system + tools + user 头前缀；实测 `cached=328/341`。Qwen3.5 的混合 SSM 层不支持按位置裁剪 KV，因此仅当前缀完全一致时续写，否则整段重建，不会输出错位上下文。
- **重建前缀复用**：历史折叠、raw 窗口滑动、rollback 导致消息前缀变化时，从预热时保留的 system+tools 快照复制 KV cache，只 prefill 动态历史；system 前缀不再重复计算。实测 5471-token 重建从约 34s 降到 5.3s（805 token），另一次 626-token 重建约 4.1s。
- **prefill 批量**：`prompt_batch_size` / `aux_prompt_batch_size`（默认 1024，最小 64）映射到 `PrefillParameters.stepSize`，用于控制长 prompt prefill 每次前向的 token 数；调大通常能提高吞吐，但会占用更多内存。配置窗口的 `batch` 字段与 JSON 键一一对应。对权重超过物理内存 45% 的大模型（如 MiniCPM5-15B-A2.5B），代码会自动把 stepSize 收紧到 512/256 并放宽 MLX 内存上限，避免 Metal GPU Timeout；日志会输出「大模型 prefill 自适应」。
- **投机解码**：当前主/辅模型均为 Qwen3.5 hybrid（GDN/Mamba 层），`MambaCache.isTrimmable == false`，mlx-swift-lm 的 `SpeculativeTokenIterator` 会在初始化时直接拒绝；两个模型的实际权重中也没有 MTP 头（config 虽写 `mtp_num_hidden_layers=1`，safetensors 中 `mtp` key 为 0），因此无法复用辅助模型起草。若后续换成全注意力、缓存可裁剪且共享 tokenizer 的主/辅模型，可再接入该路径。
- **内存上限**：`mlx_memory_limit_mb`（默认 0 = min(物理内存 65%, 9.6GB)）是 MLX 权重+KV+buffer 的总闸门；`mlx_cache_limit_mb`（默认 1024，运行时夹在 256...2048）只限制 MLX 空闲 buffer；1GB 让 decode 快 5–8%，实测 8×784-token 的 jina-v3 embedding 批在 1GB 与 2GB 下耗时基本一致（cache 占用 995MB / 1266MB），512MB 则明显偏小。主模型 `kv_cache_max_tokens`（默认 32768，约 1GB KV）和辅助模型 `aux_kv_cache_max_tokens`（默认 8192，约 100MB）是 KV 硬上限，实际上下文取 `min(配置上下文, 上限)`，内核预算同步收紧。完整 prompt 超过预算时明确报错，不会继续分配 KV。辅助模型默认（`aux_llm_kv_reuse=false`）每次后台摘要/事实抽取后立即失效 KV，开启复用后改为保留前缀缓存跨调用复用；主模型 `llm_kv_reuse` 与辅助模型的复用/量化开关各自独立，量化默认都开（KV 内存约减半）。预热前缀快照只在 ≤8192 token 时保留。RAG 检索 `topK` 封顶 20，避免 reranker 批量被模型参数放大。
- **模型常驻策略**：主模型与 Reranker 加载后常驻不自动卸载；启动时（以及切换配置后）同时预加载本地 Embedding 与 Reranker 并保持常驻，首问不再现场加载 ONNX session（实测 10~15s）；辅助模型仅在 `aux_enabled=true` 时常驻，关闭时 Agent 的 `auxLLM` 保持 `nil`（RAG 精简跳过，后台记忆/总结回退主模型）；OCR 只在解析/转换时使用（默认 2 个 Ovis 实例，同步期间并行识别）；同步、Markdown 转换或 OCR 测试结束时由 `OCRModelLifecycle` 立即卸载全部 Ovis 权重（两个实例一起释放），下次需要时再按需加载；`LocalModelFactory.unloadIdleOCRWeights()` 仅作为无在途 OCR 任务时的空闲兜底。闲时章节摘要使用更长的 10 分钟空闲窗口，避免与前台抢 GPU。provider 对象保留，不影响任何工具调用。
- 为提升缓存命中，system prompt 只保留稳定前缀（默认 `BASE_SYSTEM_PROMPT`，可由 `<workspace>/assets/system_prompt.txt` 替换），工作记忆、当天事实、checkpoint、技能与知识库状态等动态内容拼在 user 消息尾部；同一轮内的动态上下文做缓存，避免工具循环中反复变化。运行日志会输出 `[mlx-kv] reuse=… cached=… delta=…` 与 `[mlx] prompt=… cached=… generated=…`，可直接确认本轮复用了多少 token。
- Embedding 输入前缀按模型族统一处理（`EmbeddingPrefixStrategy`，ONNX / MLX / GGUF 行为一致）：nomic 使用 `search_document: ` / `search_query: `；bge-zh 只在 query 侧加 `为这个句子生成表示以用于检索相关文章：`，document 不加，bge-en / bge-m3 不加；jina 使用 `passage: ` / `query: `，并保留 `clustering: ` / `classification: ` 任务前缀；E5 使用 `passage: ` / `query: `；其他模型原样。前缀在 provider 内幂等添加，调用方不要重复拼；切片预算会按 document 前缀预留 token。mean pooling + L2 归一化；MLX embedding 从 `config.json` 读取隐藏维度。
- 模型查找顺序：配置显式路径 → `<workspace>/models/<name>` → `~/base-agent/models/<name>` → HuggingFace / FastEmbed 缓存。旧配置的 `models/<name>` 相对写法会自动去掉 `models/` 前缀后在这些根目录下查找。
- 主/辅模型支持**独立预加载与卸载**：启动时按 `auto_preload_main` 与 `llm_provider` 决定是否预加载主模型，辅助模型仅在 `aux_enabled=true` 时预加载；「加载模型」只替换对应槽位的模型实例并读入权重，另一个模型保持常驻；「卸载」只作用于当前模型。加载参数（context / temp / top_p / min_p / top_k / repeat / batch / thinking）进入模型实例缓存键，修改后会创建新实例。
- 生成、加载、预热、知识同步期间禁用模型加载/卸载/同步按钮与消息发送；配置切换会等待旧请求结束后丢弃其流式缓冲，迟到的 50ms flush 也不会写进新气泡。
- **知识同步期间释放模型**：同步开始前卸载已加载的主/辅模型并清理 LLM 缓存，同步结束（成功/失败/取消）后按同步前状态自动重新加载，主模型会重新预热。开始与恢复两处都会检查 `aux_enabled`：关闭时日志写「主模型（辅助模型未启用）」，不会卸载、创建或重新加载辅助模型。日志依次输出「已卸载主模型 / 已卸载辅助模型 / 重新加载 / 主模型预热结束」；模型未加载时输出「无需卸载」，API 模式的主模型客户端保持原样。同步期间配置窗口的加载按钮会拒绝操作。`applyConfig { 同步 }` 路径不再并行预加载模型，避免同步期间模型又常驻内存。
- 「停止同步」会立即把状态栏改为「正在停止同步…」并禁用停止按钮，同时设置 RAG 取消标志并取消同步 Task；RAG 在文件边界、embedding 批次边界以及解析完成后都会检查取消，不再等整个文件/长 OCR 完成才响应。

PDF Ovis 引擎按 `rag_ocr_model_path` / `rag_ocr_model_name` 加载，不受 `vlm_provider` 影响。

## 配置示例

```json
{
  "workspace": "~/base-agent-workspace",
  "knowledge_base": "",
  "llm_provider": "local",
  "local_llm_backend": "mlx-lm",
  "local_llm_model": "models/qwen3.5-4b-agentic-coder-v4-4bit-mlx",
  "local_llm_enable_thinking": true,
  "auto_preload_main": true,
  "aux_enabled": false,
  "rsi_enabled": false,
  "rsi_canary_stage": 0,
  "aux_llm_provider": "local",
  "aux_local_llm_backend": "mlx-lm",
  "aux_local_llm_model": "models/Qwen3.5-2B-MLX-4bit",
  "aux_max_context_tokens": 8192,
  "aux_kv_cache_max_tokens": 8192,
  "aux_temperature": 0.3,
  "aux_repetition_penalty": 1.1,
  "aux_local_llm_enable_thinking": false,
  "embedding_provider": "local",
  "local_embedding_backend": "mlx",
  "local_embedding_model": "jina-embeddings-v5-text-nano-mlx-int4",
  "local_embedding_model_path": "models/jina-embeddings-v5-text-nano-mlx-int4",
  "rag_chunk_size": 800,
  "rag_chunk_overlap": 80,
  "rag_semantic_model": "blink",
  "rag_shimmer_enabled": false,
  "rag_shimmer_model_path": "",
  "rag_vector_element_type": "int8",
  "rag_matryoshka": "auto",
  "rag_matryoshka_dim": 128,
  "rag_binary_coarse_enabled": true,
  "rag_binary_coarse_candidates": 200,
  "reranker_provider": "local",
  "local_reranker_backend": "onnx",
  "local_reranker_model": "jina-reranker-v2-base-multilingual-onnx",
  "local_reranker_model_path": "models/jina-reranker-v2-base-multilingual-onnx",
  "rag_rerank_enabled": true,
  "rag_rerank_top_n": 3,
  "rag_rerank_candidate_multiplier": 3,
  "rag_rerank_timeout_seconds": 5,
  "rag_rerank_threshold": 0.45,
  "rag_pdf_engine": "ovis",
  "rag_epub_ocr_engine": "vision",
  "rag_ocr_preprocess": true,
  "rag_ocr_binarize": true,
  "rag_ocr_model_name": "OvisOCR2-0.8B-MLX-4bit",
  "rag_storage_backend": "sqlite",
  "rag_sqlite_vec_enabled": true,
  "rag_rrf_k": 60,
  "rag_rrf_vector_weight": 0.7,
  "rag_vector_overfetch": 4,
  "rag_fts_overfetch": 4,
  "rag_retrieval_strategy": "naive",
  "rag_kg_similarity_floor": 0.2,
  "rag_kg_entity_top_k": 40,
  "rag_kg_relation_top_k": 40,
  "rag_kg_max_chunks_per_hit": 5,
  "rag_kg_entity_token_budget": 400,
  "rag_kg_relation_token_budget": 600,
  "rag_kg_chunk_token_budget": 2000,
  "rag_kg_total_token_budget": 3000,
  "rag_kg_max_entities_per_chunk": 20,
  "rag_kg_max_relations_per_chunk": 50,
  "rag_kg_max_description_chars": 100,
  "rag_kg_extraction_format": "json",
  "rag_kg_max_concurrency": 1,
  "rag_mode": "vector",
  "decision_model_backend": "mlx-vlm",
  "decision_model_path": "models/PKU-KCL-Meteor-0.8B-mlx-int4",
  "decision_coarse_candidates": 50,
  "decision_use_core_sentences": true,
  "decision_core_sentence_count": 3,
  "decision_top_n": 5,
  "auto_download_missing_models": true,
  "memory_wiki_dreaming_enabled": true
}
```

旧版  配置键（`llm_mode`、`llm_backend`、`llm_model_path`、`aux_llm_*`、`rag_embedding_backend`、`rag_embedding_model_path`、`rag_rerank_backend`、`rag_rerank_model_path`、`rag_rerank_mlx_model_path`）在 canonical 键缺失时自动兼容；`mlx` / `mlx_lm` 归一化为 `mlx-lm`，`llama.cpp` / `llama_cpp` 归一化为 `gguf`，`openai` 归一化为 `api`。

使用纯 API 模式时设置：

```json
{
  "llm_provider": "api",
  "base_url": "https://api.openai.com/v1",
  "api_key": "sk-...",
  "model": "gpt-4o-mini"
}
```

## 项目结构

```
Package.swift
Sources/
  CSQLiteVec/                  # sqlite-vec v0.1.9 amalgamation（静态编入）
  CJieba/                      # cppjieba C API shim + 随包词典（FTS5 中文预分词）
  ColBERTReader/               # 极速检索模式：ColBERT 多向量入库/粗筛/MaxSim/ANN
  RAGBenchmark/                # 检索准确率与耗时对比 CLI（普通 RAG vs 检索阅读）
  BaseAgentCore/
    Core/                      # JSONValue / ChatMessage / Tool 协议 / Config
    Kernel/                    # 三态自动机、Session、预算、L0-L4 压缩
    LLM/                       # OpenAI 兼容 SSE 客户端 + LLMService 协议
    Local/                     # MLX / ONNX / Tokenizer / 模型注册表
    RAG/
      Parsers/                 # PDFKit / Ovis / Vision / EPUB / Office / HTML
      Chunking/                # NaturalLanguage 切片、大纲与 JiebaTokenizer（FTS 分词）
      Storage/                 # SQLite、sqlite-vec、FTS5、VectorStore
      KnowledgeGraph/          # 实体/关系抽取、vec0 向量、SwiftGraph、五策略检索
      Retrieval/               # CharacterNgramBM25 核心句、MeteorDecisionScorer 决策判定
      VectorBackfillService.swift  # 后台向量/编码回填（进度落库、重启续做、退避重试）
      ColBERTReaderService.swift  # 极速检索模式封装（下载/入库/检索/ANN/清理）
      Wiki/                    # 知识 Wiki：WikiBuilder 词条蒸馏 + WikiStore FTS5 索引
      RAGEngine.swift          # 同步、Manifest、检索、rerank、四模式分流（含 Wiki）
    Tools/                     # 组合工具（file_tools/web_scan/long_memory/skill_tools/rag_tools）
                               # + 独立工具（web_search/code_run/shell_run/ask_user/plan/schedule_task/MCP）
                               # + Web 搜索适配器与 50 源备用目录（WebSearchTool/WebSearchBackupEngines）
    Scheduling/                # 定时任务模型、schedules.json 存储、DispatchSourceTimer 调度器
    Memory/                    # 记忆 Wiki（memwiki/FTS5 BM25 + 抽取 + Dreaming）、工作记忆、memory graph
    Skills/                    # 技能发现、SQLite 静态混合检索（blink/shimmer）与按需自下载
    Agent/                     # Agent 门面、工具工厂、系统提示
    RSI/                       # SPAR 九阶段闭环、固定探针、挖掘/提案/评测门、谱系与经验库、空闲调度
  BaseAgentApp/                # SwiftUI 界面（含 RSIAppCoordinator 空闲后台接线）
Vendor/mcp-swift-sdk/          # 官方 MCP Swift SDK（本地 vendor）
Vendor/cppjieba/               # cppjieba header-only C++ 源码（Swift 侧通过 CJieba 包装）
Tests/BaseAgentCoreTests/      # XCTest
docs/软件设计文档.md
```

## 已知限制

- 知识图谱依赖辅助模型的抽取质量：2B 能稳定抽到核心实体与主干关系，但次要实体（技术/地点）和个别关系类型可能漏抽或误标；0.8B 实测无法稳定输出完整关系行，不建议用于图谱构建。图谱规模远小于切片全库，vec0 不可用时回退精确余弦扫描。
- PDFKit 不暴露内嵌图片与表格区域坐标：Ovis 引擎用「文本列对齐」启发式判断表格页并整页交给 VLM，未实现参考项目的表格裁剪回填与内嵌原图优先。
- EPUB 以 spine 文件为章节单位，未按 TOC 锚点二次切章。扫描版 EPUB 仅在「章节文字层低于阈值且含图片」时对该章图片逐页 OCR；纯 CSS 背景图、SVG 矢量图（非 `<image>` 引用）和加密字体渲染的文字不在识别范围内。
- 子进程未使用 `setsid`，超时/取消通过递归进程树终止实现；极端的双重 fork 守护进程仍可能逃逸。
- 本地 MLX/ONNX/GGUF 权重未随仓库提供；首次使用需自行下载到 `<workspace>/models/<name>` 或 `~/base-agent/models/<name>`。真实模型推理需在目标机器验证。
- 自动参考索引分区只导入与当前 ColBERT 模式一致的目录，只参与检索（大纲工具不覆盖），以可写连接打开而非只读挂载；检测为 15 秒轮询而非文件系统事件。完备标记跳扫意味着绕过正常入库直改库造成的缺口不会被自动发现，用「补做向量」强制复核。
- 定时任务由 App 进程内的 `DispatchSourceTimer` 驱动：应用退出后不会继续执行，系统睡眠期间不触发（唤醒后补跑一次）；规则支持「每 N 分钟」「每天 HH:mm」「每周 X HH:mm」「指定日期 HH:mm」与「N 分钟/小时后一次性」，不支持 cron / 每月 / 农历表达式。无人值守执行时高风险工具按用户创建任务时批准的指令自动放行，请只创建可信任务。
- 主/辅 LLM 支持 MLX-LM / MLX-VLM / GGUF / ONNX；OCR VLM 支持 MLX / GGUF+mmproj（ONNX VLM 暂无通用图适配）；Embedding / Reranker 支持 ONNX / FastEmbed / MLX / GGUF。FastEmbed 复用 ONNX 运行时及其缓存目录。GGUF 与 ONNX 均在进程内运行，不需要外部 server 或 Python。
- ONNX LLM 的空 KV 按 float32 + `config.json` 的层数/KV 头数/head_dim 初始化；fp16 past 或非标准 KV 布局的导出会给出明确错误，需要针对性适配。
- 本机已实测：GGUF LLM（Qwen3.5-9B，CPU 与 Metal GPU，工具调用正常）、GGUF VLM（Qwythos-9B + mmproj，OCR 输出正确）、GGUF Embedding（nomic-embed-text-v1.5，768 维）、GGUF system 前缀预热复用、MLX-VLM 主模型（Qwen3.5-2B）。ONNX LLM、ONNX VLM 与 GGUF Reranker 的代码路径已接入，但当前机器没有对应模型，未做推理实测；缺少模型或运行时会给出明确错误。
- `web_search` 的通用网页引擎受目标站反爬影响：Google 常返回 JS 验证页，Bing 不支持无 JS 翻页，搜狗/百度/DuckDuckGo 高频调用可能触发验证码；失败按引擎隔离并在状态行标注。`engines="backup"` 全量查询 50 个备用源约 9 秒，自动补位只取最快的 8 个（约 3 秒）。
- 配置窗口覆盖主要参数；MCP 服务器列表等高级配置仍可直接编辑 `~/.base-agent/config.json`。
- 决策判定模式一次判定要对粗筛切片逐片模型前向（默认 50 片、batch=8 约 7 批），大知识库会明显慢于向量/极速模式；后端下拉虽列三种，当前实现统一走 MLX-VLM 加载 readout。
- 后台向量/编码回填阶段单 Task 串行、由底层 provider 保证模型串行，设置面板的 AdaptiveEmbeddingScheduler 子批参数（batch/token 预算）在同步阶段生效、回填阶段不生效；回填 batch 固定 16（向量）/ 8（ColBERT）。
- FTS 分词方式变化不进 ingest 签名：从旧版 `NLTokenizer` + bigram 索引升级到 cppjieba 索引后，历史库需要执行一次全量同步或「重建向量库」才会重建 `chunks_fts`；仅切换 RAG 模式仍不需要重建。
- cppjieba 词典约 13MB，会让 DMG 从约 38MB 增至约 44MB；2,000 文档基准下 FTS 库体积约 +23.5%。词典加载失败时会回退旧分词路径，但旧库与新查询模式混用可能降低中文召回，建议按上一条重建索引。
- RSI 状态与用户工作区隔离，App 接线按 `rsi_canary_stage` 分阶段灰度（默认 0：只跑固定探针评测、失败挖掘与周期报告，不自动修改 harness）；阶段 1 提案 dryRun、阶段 2 才允许合并、阶段 3 另允许经验晋升，需显式配置。合并后的 harness 在下次重建 Agent 后才生效。
- 知识 Wiki 抽取质量依赖辅助模型能力：4B 模型真机验证约 24 页词条（单轮输出受 `maxOutputChars=8000` 字符即 GAPS 收尾约束），2B 可稳定出词条但细节抽取偏浅，0.8B 不建议用于 Wiki 构建。质检闭环（`WikiVerifier`）能修正事实句错误但无法凭空补写缺失主题；同主题散页 `-extended`/`-N` 变体在归并 pass 收敛前会短暂共存，属正常中间状态。离线排查可运行 `scripts/wiki-quality-report.py <wiki目录>`（只读，统计覆盖/空壳/复读残留/悬空双链/FTS 索引）。
- 长期记忆 Wiki（memwiki）的抽取仍受辅助模型判断影响：质量护栏会硬拒系统提示、工具原始输出、抓取新闻、一次性数值、未确认推断与无教训失败，但不保证每条抽取都精准；Dreaming 按 24h 节流做重复归并、退化页清理与冲突复核，人工可直接编辑 `<workspace>/memwiki/*.md` 与 `_index.md`，下次 `sync()` 自动增量同步。
- 章节摘要偶发跨主题拼贴（如"霍乱与罗马的感官地图"）属模型粒度偏好，非 bug；全书摘要去重（2-gram 包含率 ≥0.85）在极端情况下可能把两章描述同一事件但侧重不同的句子合并，已保守设阈值避免误杀。
- Wiki 模式用 LLM 蒸馏词条，质量依赖辅助/主模型，可能漏掉细粒度条目；检索是 FTS5 BM25 关键词加权而非语义召回，命中分数与向量模式不可比。词条不随知识同步自动更新，源内容变化后需重新构建 Wiki；删除文档后旧词条页会保留到下次重建。
- 从源码构建依赖本地 ONNX Runtime SwiftPM checkout 与 XCFramework；干净克隆不能直接 `swift build`。运行发布 DMG 不受此限制。
- 退出收尾采用「等待 + 超时强制放行」策略：RSI 周期最多等 5 秒、闲时摘要最多等 3 秒、整体最多等 10 秒。超时会放弃剩余收尾直接退出，以牺牲部分清理换取不会卡死在后台任务上。


## License

GPLv3（见 [LICENSE](LICENSE)）。
