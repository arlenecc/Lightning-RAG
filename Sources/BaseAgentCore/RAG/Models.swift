import Foundation

// MARK: - 文档与切片

/// 解析器输出的统一文档结构。
public struct ParsedDocument: Sendable {
    public var text: String
    public var source: String
    /// 章节/标题大纲（供 rag_outline 使用），例如 "第一章 ...\n  1.1 ..."。
    public var outline: String
    /// 目录结构条目：PDF 目录页带印刷页码，结构化格式（NCX/nav、Office
    /// 样式标题、HTML h 标签、Markdown/RST/LaTeX 标题）带排版层级。
    /// 各解析器统一填充，最终由 `OutlineResolver` 的 toc 候选择优。
    public var tocEntries: [TOCEntry]
    /// 解析器用于日志/诊断的元信息。
    public var metadata: [String: String]
    public var pageCount: Int

    public init(text: String, source: String, outline: String = "",
                metadata: [String: String] = [:], pageCount: Int = 0,
                tocEntries: [TOCEntry] = []) {
        self.text = text
        self.source = source
        self.outline = outline
        self.metadata = metadata
        self.pageCount = pageCount
        self.tocEntries = tocEntries
    }
}

public struct Chunk: Sendable, Identifiable {
    public var id: String
    public var text: String
    public var source: String
    public var chunkIndex: Int
    /// 可选章节/标题路径，用于过滤与展示。
    public var heading: String
    public var metadata: [String: String]

    public init(text: String, source: String, chunkIndex: Int,
                heading: String = "", metadata: [String: String] = [:]) {
        self.id = "\(VectorStore.hashSource(source))_\(chunkIndex)"
        self.text = text
        self.source = source
        self.chunkIndex = chunkIndex
        self.heading = heading
        self.metadata = metadata
    }
}

public struct SearchHit: Sendable, Identifiable {
    /// chunks 表主键（rowid）。
    public var rowID: Int64
    public var text: String
    public var source: String
    public var chunkIndex: Int
    public var heading: String
    /// 最终分数（RRF 融合值或 rerank 语义分）。
    public var score: Double
    /// 各路原始分数，用于调试。
    public var vectorScore: Double?
    public var ftsScore: Double?
    public var rrfScore: Double?
    /// stage 1 二值粗筛的汉明相似度；未走二值粗筛时为 nil。
    public var binaryScore: Double?
    /// 静态向量模式的 shimmer 稀疏路原始分；其它模式为 nil。
    public var sparseScore: Double?

    public var id: Int64 { rowID }

    public init(rowID: Int64, text: String, source: String, chunkIndex: Int,
                heading: String = "", score: Double = 0,
                vectorScore: Double? = nil, ftsScore: Double? = nil,
                rrfScore: Double? = nil, binaryScore: Double? = nil,
                sparseScore: Double? = nil) {
        self.rowID = rowID
        self.text = text
        self.source = source
        self.chunkIndex = chunkIndex
        self.heading = heading
        self.score = score
        self.vectorScore = vectorScore
        self.ftsScore = ftsScore
        self.rrfScore = rrfScore
        self.binaryScore = binaryScore
        self.sparseScore = sparseScore
    }
}

// MARK: - 检索即展示（Retrieval-as-Presentation）

/// 一条召回切片的展示卡片。全部召回切片作为气泡附在回复后供用户点开；
/// 只有排名最高的一片进模型上下文（`isPrimary`）。
public struct RAGCitation: Sendable, Identifiable, Equatable {
    /// 切片唯一标识（naive 路径为 chunks 表 rowID；KG 路径为图谱 chunk id）。
    public var id: String
    /// 1-based 展示排名（跨多次检索去重合并后按到达顺序编号）。
    public var rank: Int
    /// 来源文件名（不含目录）。
    public var source: String
    /// 章节/标题路径，可能为空。
    public var heading: String
    /// 切片原文（气泡弹窗展示，不截断）。
    public var text: String
    /// 最终分数（RRF 融合值或 rerank 语义分）。
    public var score: Double
    /// 是否进模型上下文供总结。wiki 双轨模式下 wiki top-1 与原文 top-1 均为 true。
    public var isPrimary: Bool

    public init(id: String, rank: Int, source: String, heading: String = "",
                text: String, score: Double = 0, isPrimary: Bool = false) {
        self.id = id
        self.rank = rank
        self.source = source
        self.heading = heading
        self.text = text
        self.score = score
        self.isPrimary = isPrimary
    }
}

/// 召回后统一的上下文组装：top-1 原文直入，其余分片合并后做一次核心观点句提取。
///
/// 不再用判定模型逐片做二元相关过滤——弱模型容易把召回的全部切片判成不相关，
/// 让明明命中的材料整个丢掉。`### [` 分节标记保留内核 trimRagHistory /
/// condenseIfNeeded 的逐片压缩语义。
public func compressedRAGContext(_ citations: [RAGCitation],
                                 query: String? = nil,
                                 coreSentenceTopN: Int = 5,
                                 isCancelled: (() -> Bool)? = nil) throws -> String {
    guard let first = citations.first else {
        return "（知识库中未找到相关内容）"
    }
    // 目录/章节清单类问句：核心句提取会把「第X章 …… 页码」压掉，直接给原文。
    if let query, RAGEngine.isOutlineQuery(query) {
        let outlines = citations.filter { RAGEngine.looksLikeOutlineText($0.text) }
        if !outlines.isEmpty {
            let blocks = outlines.prefix(8).enumerated().map { index, c in
                "### [\(index + 1)] 来源: \(c.source) (分数: "
                    + String(format: "%.4f", c.score) + ")\n"
                    + String(c.text.prefix(1_500))
            }.joined(separator: "\n\n")
            return "已召回目录/章节结构切片（原文，供列目录与按章节检索）：\n\n" + blocks
        }
    }
    let heading = first.heading.isEmpty ? "" : "\n章节: \(first.heading)"
    let top1 = "### [1] 来源: \(first.source) (分数: "
        + String(format: "%.4f", first.score) + ")\(heading)\n\(first.text)"
    let rest = Array(citations.dropFirst())
    guard !rest.isEmpty else {
        return "本次检索召回 1 条相关分片，已全部进入上下文：\n\n" + top1
    }
    let merged = rest.map(\.text).joined(separator: "\n")
    // 滑窗 TextRank 是同步 CPU 活：限制送入体量并透传取消，避免长分片叠加
    // 造成数秒不可中断的卡顿（top-1 原文已完整保留，这里只做补充压缩）。
    let budget = 20_000
    let sample = merged.count > budget ? String(merged.prefix(budget)) : merged
    let core = try CoreOpinionExtractor.extractScanningAll(
        sample, topN: max(1, coreSentenceTopN), isCancelled: isCancelled)
    let body = core.isEmpty
        ? String(sample.prefix(2_000))
        : core.map { "- \($0)" }.joined(separator: "\n")
    let truncated = merged.count > budget
        ? "\n（其余分片合计 \(merged.count) 字，取前 \(budget) 字提取核心句）" : ""
    let sources = rest.map { c in
        c.source.isEmpty ? c.heading : (c.source as NSString).lastPathComponent
    }.joined(separator: "、")
    return "本次共召回 \(citations.count) 条相关分片：得分最高的 1 条原文进入上下文，"
        + "其余 \(rest.count) 条（\(sources)）合并后提取核心观点句如下：\n\n"
        + top1 + "\n\n### [2] 其余分片核心观点句（\(rest.count) 条）\n" + body + truncated
}

/// 检索即展示的检索产出：`context` 只含进模型上下文的内容
/// （默认检索为相关切片的压缩句，其余模式为 top-1 切片 + 图谱实体/关系），
/// `citations` 是采纳的切片，供 UI 气泡展示；`maxScore` 是召回阶段最高分，
/// 供内核判定「是否已达完成度」。
public struct RAGRetrievalOutcome: Sendable {
    public var context: String
    public var citations: [RAGCitation]
    public var maxScore: Double
    /// 是否确认「材料已就位」（内核完成度快通道依据）。二元相关过滤移除后，
    /// 语义改为「本次检索有精排/召回命中且已采纳切片」；无命中为 false。
    public var relevanceConfirmed: Bool

    public init(context: String, citations: [RAGCitation], maxScore: Double = 0,
                relevanceConfirmed: Bool = false) {
        self.context = context
        self.citations = citations
        self.maxScore = maxScore
        self.relevanceConfirmed = relevanceConfirmed
    }
}

public struct DocumentRecord: Sendable, Equatable {
    public var docID: String
    public var docName: String
    public var digest: String
    public var chapters: String
    public var mdPath: String
    /// 入库时的正文哈希；空字符串表示旧库记录。
    public var contentHash: String
    /// 大纲来源（toc / parser / regex / none）与质量分，旧库为空串与 0。
    public var outlineSource: String
    public var outlineQuality: Double

    public init(docID: String, docName: String, digest: String,
                chapters: String = "", mdPath: String = "",
                contentHash: String = "", outlineSource: String = "",
                outlineQuality: Double = 0) {
        self.docID = docID
        self.docName = docName
        self.digest = digest
        self.chapters = chapters
        self.mdPath = mdPath
        self.contentHash = contentHash
        self.outlineSource = outlineSource
        self.outlineQuality = outlineQuality
    }
}

// MARK: - 模型协议

public protocol EmbeddingProvider: AnyObject, Sendable {
    var identifier: String { get }
    var dimension: Int { get }
    /// provider 是否已就绪。模型缺失时的占位实现返回 false，
    /// 此时 `dimension` / `identifier` 不代表真实配置，不能用于索引一致性校验。
    var isAvailable: Bool { get }
    func embedDocuments(_ texts: [String]) async throws -> [[Float]]
    func embedQuery(_ text: String) async throws -> [Float]
    /// 预加载权重并做一次最小推理（分配 session / 编译图），让首次检索不再现加载。
    func preload() async throws
    /// 释放模型权重，provider 本身保留；下次调用会按需重新加载。
    func unload() async
    /// 底层模型可安全并发推理的调用数：ONNX session.run 线程安全可并发；
    /// MLX 受全局 Metal 队列限制只能串行。调度器据此限流。
    var maxConcurrentRuns: Int { get }
}

public extension EmbeddingProvider {
    /// 默认实现：真实 provider 一律就绪，只有占位实现覆盖为 false。
    var isAvailable: Bool { true }
}

/// 批量查询嵌入（可选能力）：一次把多条检索文本送进模型，避免逐条调用。
///
/// 未实现该协议的 provider 由调用方回退到逐条 `embedQuery`；实现方必须对每条
/// 文本使用与 `embedQuery` 完全一致的 query 任务类型与前缀。
public protocol EmbeddingQueryBatching: AnyObject, Sendable {
    func embedQueries(_ texts: [String]) async throws -> [[Float]]
}

/// 一次同时返回主向量与二值签名。签名必须来自原生输出（截断/量化之前）。
public struct BinaryEmbeddingOutput: Sendable {
    public var vectors: [[Float]]
    public var signatures: [Data]

    public init(vectors: [[Float]], signatures: [Data]) {
        self.vectors = vectors
        self.signatures = signatures
    }
}

/// 能提供二值签名的 embedding。
public protocol EmbeddingBinarySigning: AnyObject, Sendable {
    /// 签名位宽，必须是 8 的倍数。
    var binaryDimension: Int { get }
    /// 签名来源标识，用于 bin 表 meta 一致性校验。
    var binarySourceIdentifier: String { get }
    func embedDocumentsWithSignatures(_ texts: [String]) async throws -> BinaryEmbeddingOutput
    func embedQueryWithSignature(_ text: String) async throws
        -> (vector: [Float], signature: Data)
}

public extension EmbeddingBinarySigning where Self: EmbeddingProvider {
    var binaryDimension: Int { ((dimension + 7) / 8) * 8 }
    var binarySourceIdentifier: String { identifier }

    func embedDocumentsWithSignatures(_ texts: [String]) async throws -> BinaryEmbeddingOutput {
        let vectors = try await embedDocuments(texts)
        let bitDimension = binaryDimension
        return BinaryEmbeddingOutput(
            vectors: vectors,
            signatures: vectors.map {
                VectorEncoder.encodeSignature($0, bitDimension: bitDimension)
            })
    }

    func embedQueryWithSignature(_ text: String) async throws
        -> (vector: [Float], signature: Data) {
        let vector = try await embedQuery(text)
        return (vector,
                VectorEncoder.encodeSignature(vector, bitDimension: binaryDimension))
    }
}

/// 能提供精确 token 计数的 embedding：切片时改用模型真实分词器控长，
/// 避免估算误差把块推出模型上下文窗口。
public protocol EmbeddingTokenCounting: Sendable {
    /// 单条文本可安全送入模型的最大内容 token 数：
    /// 已扣除 [CLS]/[SEP] 等特殊 token与模型专属前缀。
    var maxContentTokens: Int { get }
    /// 同步 token 计数器（不含特殊 token）；分词器不可用时返回 nil。
    func makeTokenCounter() async -> (@Sendable (String) -> Int)?
}

/// embedding 模型对落盘元素类型的硬性要求。
///
/// 返回非 nil 时覆盖 `rag_vector_element_type`。当前没有内置模型使用该约束
/// （jina-v5 已开放 int8 / fp32 / fp16 / bin）；保留协议供未来模型按语义强制。
public protocol EmbeddingVectorElementConstraining: Sendable {
    var requiredVectorElementType: VectorElementType? { get }
}

public extension EmbeddingProvider {
    /// 默认用一条极短查询把权重与推理路径拉起来；各后端无需单独实现。
    func preload() async throws {
        _ = try await embedQuery("warmup")
    }

    func unload() async {}
    var maxConcurrentRuns: Int { 1 }
}

public protocol RerankProvider: AnyObject, Sendable {
    var identifier: String { get }
    /// 返回与 candidates 等长的相关性分数（越大越相关）。
    func rerank(query: String, documents: [String]) async throws -> [Double]
    /// 预加载权重并跑一次最小 pair，让首次检索不再现加载。
    func preload() async throws
    /// 释放模型权重，provider 本身保留；下次调用会按需重新加载。
    func unload() async
}

public extension RerankProvider {
    /// 默认用一条极短的 query/document 触发模型加载。
    func preload() async throws {
        _ = try await rerank(query: "warmup", documents: ["warmup"])
    }

    func unload() async {}
}

/// 启动预加载结果：`loaded` 是已常驻的 provider 标识，`failures` 是失败描述。
public struct RAGPreloadOutcome: Sendable, Equatable {
    public var loaded: [String]
    public var failures: [String]

    public init(loaded: [String] = [], failures: [String] = []) {
        self.loaded = loaded
        self.failures = failures
    }
}

// MARK: - 进度回调

public struct IngestProgress: Sendable {
    public var stage: String
    public var current: Int
    public var total: Int
    public var message: String

    public init(stage: String, current: Int = 0, total: Int = 0, message: String = "") {
        self.stage = stage
        self.current = current
        self.total = total
        self.message = message
    }
}
