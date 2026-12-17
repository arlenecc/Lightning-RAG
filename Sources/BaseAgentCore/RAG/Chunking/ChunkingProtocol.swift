import Foundation

/// 切片策略：
/// - structured：按标题/段落结构切片；
/// - semantic：句子间语义相似度低谷处断开（需要 embedding）；
/// - recursive：结构/语义都不可用或超长时的递归回退（字符/句子/token）。
public enum ChunkVariant: String, Sendable {
    case structured
    case semantic
    case recursive
    case hybrid
}

/// 切片长度计数模式。char 模式纯按字符数切，不调用任何 tokenizer；
/// tokens 模式全程用 embedding 精确 tokenizer（慢，但按真实 token 计长）。
public enum ChunkCountingMode: String, Sendable {
    case characters
    case tokens
}

public struct ChunkingOptions: Sendable {
    /// 单片 token 预算（含 overlap）。配置默认 800/40（jina-v3 推理前统一压到
    /// 1024 token）；这里的 500/50 只是无配置时的保守回退，实际生效值由
    /// `RAGEngine.resolvedChunkingOptions` 按 embedding 模型窗口收口。
    public var chunkSizeTokens: Int
    /// 相邻切片重叠的 token 数（默认 5%），计入 `chunkSizeTokens` 总预算。
    public var overlapTokens: Int
    /// 允许与相邻片段合并的最小长度（token）。
    public var minChunkTokens: Int
    /// 语义切分阈值：相邻句子相似度低于该值时断开。
    public var semanticThreshold: Double
    public var enableSemantic: Bool
    /// 长度计数器：char 模式为 `String.count`，tokens 模式为 embedding tokenizer。
    public var tokenCounter: @Sendable (String) -> Int
    /// 计数模式（默认按字符）。
    public var countingMode: ChunkCountingMode

    public init(chunkSizeTokens: Int = 500, overlapTokens: Int = 25,
                minChunkTokens: Int = 60,
                semanticThreshold: Double = 0.55, enableSemantic: Bool = true,
                tokenCounter: @escaping @Sendable (String) -> Int = { (text: String) -> Int in text.count },
                countingMode: ChunkCountingMode = .characters) {
        self.chunkSizeTokens = chunkSizeTokens
        self.overlapTokens = overlapTokens
        self.minChunkTokens = minChunkTokens
        self.semanticThreshold = semanticThreshold
        self.enableSemantic = enableSemantic
        self.tokenCounter = tokenCounter
        self.countingMode = countingMode
    }

    public init(config: AgentConfig) {
        let mode = ChunkCountingMode(rawValue: config.ragChunkCountingMode) ?? .characters
        let counter: @Sendable (String) -> Int
        if mode == .characters {
            counter = { (text: String) -> Int in text.count }
        } else {
            counter = { EmbeddingTokenEstimator.count($0) }
        }
        self.init(chunkSizeTokens: config.ragChunkSize,
                  overlapTokens: config.ragChunkOverlap,
                  semanticThreshold: 0.55,
                  enableSemantic: config.ragSemanticChunking,
                  tokenCounter: counter,
                  countingMode: mode)
    }

    /// 递归片段最终要与 overlap 拼在同一片，正文预算先扣除 overlap
    /// 与分隔符的 token，保证拼好后仍不超过 `chunkSizeTokens`。
    var contentBudgetTokens: Int {
        let reserved = overlapTokens > 0 ? overlapTokens + 2 : 0
        return max(1, chunkSizeTokens - reserved)
    }
}

public protocol TextChunkingStrategy: AnyObject {
    func chunk(document: ParsedDocument, variant: ChunkVariant) async -> [Chunk]
}

public struct OutlineNode: Sendable, Equatable {
    public var level: Int
    public var title: String
    public var start: Int
    public var end: Int
    /// 目录页给出的印刷页码；从正文正则识别的标题为 nil。
    public var page: Int?

    public init(level: Int, title: String, start: Int, end: Int, page: Int? = nil) {
        self.level = level
        self.title = title
        self.start = start
        self.end = end
        self.page = page
    }

    public func render(indent: Int = 0) -> String {
        String(repeating: "  ", count: max(0, level - 1)) + title
    }
}
