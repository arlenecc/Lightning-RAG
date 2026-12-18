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
    /// 语义切分阈值（上限）：相邻句子相似度低于该值时断开。
    public var semanticThreshold: Double
    /// 自适应阈值下限。potion 等相似度整体偏低的模型需要 0.15 兜底；
    /// blink 的相邻句余弦整体更低（p10 接近 0），应设更低值（如 0.05）
    /// 才能保留真实的「相对低谷」语义，否则大量句子被当成主题边界。
    public var semanticThresholdFloor: Double
    public var enableSemantic: Bool
    /// 长度计数器：char 模式为 `String.count`，tokens 模式为 embedding tokenizer。
    public var tokenCounter: @Sendable (String) -> Int
    /// 计数模式（默认按字符）。
    public var countingMode: ChunkCountingMode
    /// 语义分片模型：`blink` / `potion`。
    public var semanticModel: String

    public init(chunkSizeTokens: Int = 500, overlapTokens: Int = 25,
                minChunkTokens: Int = 60,
                semanticThreshold: Double = 0.55, semanticThresholdFloor: Double = 0.15,
                enableSemantic: Bool = true,
                tokenCounter: @escaping @Sendable (String) -> Int = { (text: String) -> Int in text.count },
                countingMode: ChunkCountingMode = .characters,
                semanticModel: String = "blink") {
        self.chunkSizeTokens = chunkSizeTokens
        self.overlapTokens = overlapTokens
        self.minChunkTokens = minChunkTokens
        self.semanticThreshold = semanticThreshold
        self.semanticThresholdFloor = semanticThresholdFloor
        self.enableSemantic = enableSemantic
        self.tokenCounter = tokenCounter
        self.countingMode = countingMode
        self.semanticModel = semanticModel
    }

    public init(config: AgentConfig) {
        let mode = ChunkCountingMode(rawValue: config.ragChunkCountingMode) ?? .characters
        let counter: @Sendable (String) -> Int
        if mode == .characters {
            counter = { (text: String) -> Int in text.count }
        } else {
            counter = { EmbeddingTokenEstimator.count($0) }
        }
        let semanticModel = config.ragSemanticModel.lowercased()
        // blink 相邻句相似度整体更低，0.15 地板会把普通句子误判成主题边界；
        // potion 保留原来的 0.15。
        let floor = semanticModel == "blink" ? 0.05 : 0.15
        self.init(chunkSizeTokens: config.ragChunkSize,
                  overlapTokens: config.ragChunkOverlap,
                  semanticThreshold: 0.55,
                  semanticThresholdFloor: floor,
                  enableSemantic: config.ragSemanticChunking,
                  tokenCounter: counter,
                  countingMode: mode,
                  semanticModel: semanticModel)
    }

    /// 递归片段最终要与 overlap 拼在同一片，正文预算先扣除 overlap
    /// 与分隔符的 token，保证拼好后仍不超过 `chunkSizeTokens`。
    var contentBudgetTokens: Int {
        let reserved = overlapTokens > 0 ? overlapTokens + 2 : 0
        return max(1, chunkSizeTokens - reserved)
    }
}

/// 语义分片的相邻句相似度提供方。按配置选择 blink / potion；
/// 模型缺失或加载失败时回退到 potion（再失败由 SemanticChunker 回退词法相似度）。
public enum SemanticSimilarity {
    /// blink 模型单例：ONNX 会话加载 64MB 权重约数秒，不能每次切片都重建。
    /// 用目录路径做 key，模型切换/下载后自动重建。
    private static let lock = NSLock()
    private static var cachedBlink: (path: String, model: BlinkStaticEmbedding)?

    private static func sharedBlink() -> BlinkStaticEmbedding? {
        guard let directory = BlinkStaticEmbedding.modelDirectory() else { return nil }
        let path = directory.path
        lock.lock()
        if let cached = cachedBlink, cached.path == path {
            lock.unlock()
            return cached.model
        }
        lock.unlock()
        guard let model = try? BlinkStaticEmbedding(modelDirectory: directory) else { return nil }
        lock.lock()
        cachedBlink = (path, model)
        lock.unlock()
        return model
    }

    public static func make(config: AgentConfig) -> @Sendable ([String]) -> [Double]? {
        let model = config.ragSemanticModel.lowercased()
        if model == "blink", let blink = sharedBlink() {
            return { sentences in
                guard let vectors = try? blink.encode(sentences),
                      vectors.count == sentences.count else { return nil }
                return (0..<max(0, sentences.count - 1)).map { index in
                    Double(BlinkStaticEmbedding.cosine(vectors[index], vectors[index + 1]))
                }
            }
        }
        return { PotionSentenceSimilarity().adjacentCosines($0) }
    }

    /// 按当前配置取语义阈值下限：blink 相似度整体偏低，0.15 会误判边界。
    public static func thresholdFloor(_ config: AgentConfig) -> Double {
        config.ragSemanticModel.lowercased() == "blink" ? 0.05 : 0.15
    }

    /// 当前生效的语义模型名（供日志/诊断）。
    public static func resolvedName(_ config: AgentConfig) -> String {
        config.ragSemanticModel.lowercased() == "blink"
            && BlinkStaticEmbedding.modelDirectory() != nil ? "blink" : "potion"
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
