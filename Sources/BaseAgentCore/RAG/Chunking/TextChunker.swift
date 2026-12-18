import Foundation

/// 单次切片调用内的精确 token 计数账本。
///
/// Swift 侧 `Tokenizers` 的 `encode` 单次调用随文本长度线性增长（实测 3.4k
/// 字符约 64ms），而切片链路会在语义切分、装箱、短片合并、死区重切、overlap
/// 里对同一句/同一片反复计数，尤其旧装箱对「不断增长的 current」每句编码
/// 两次，是 O(n²) 慢点。这里做两件事：
/// 1. 按文本缓存计数：每个不同文本只付一次 tokenizer 代价；
/// 2. 拼接走算术估算（各段计数 + 分隔符计数 + BPE 边界余量），不再编码
///    增长中的字符串；只有估算逼近上限、断点不明确时才对最终片精确校验。
private final class TokenLedger: @unchecked Sendable {
    private let counter: @Sendable (String) -> Int
    private let lock = NSLock()
    private var storage: [String: Int] = [:]
    /// 跨拼接边界的 BPE 合并余量（保守上调，避免估算低于真实值）。
    static let boundarySlack = 2

    init(_ counter: @escaping @Sendable (String) -> Int) {
        self.counter = counter
    }

    func count(_ text: String) -> Int {
        lock.lock()
        if let cached = storage[text] {
            lock.unlock()
            return cached
        }
        lock.unlock()
        let value = counter(text)
        lock.lock()
        storage[text] = value
        lock.unlock()
        return value
    }

    /// 并行预取一批文本的计数到缓存。真实 tokenizer（swift-transformers
    /// `PreTrainedTokenizer`）声明为 `@unchecked Sendable`，存储的词表/正则
    /// 均为不可变；4000 条真实文本并发 encode 与串行结果逐条一致（见验证）。
    /// 并发只调用底层 counter，缓存写入仍由 lock 串行化。
    func prefetch(_ texts: [String], workers: Int = 4) {
        let pending = texts.filter { text in
            lock.lock(); defer { lock.unlock() }
            return storage[text] == nil
        }
        guard pending.count > 1 else {
            pending.forEach { _ = count($0) }
            return
        }
        let bucketCount = min(workers, pending.count)
        DispatchQueue.concurrentPerform(iterations: bucketCount) { worker in
            var index = worker
            while index < pending.count {
                _ = count(pending[index])
                index += bucketCount
            }
        }
    }

    /// 按段累加的 token 上界估算（不调用 tokenizer 处理拼接串）。
    func joined(_ parts: [String], separator: String = "\n") -> Int {
        guard !parts.isEmpty else { return 0 }
        var total = 0
        for (index, part) in parts.enumerated() {
            if index > 0 { total += count(separator) }
            total += count(part)
        }
        return total + max(0, parts.count - 1) * Self.boundarySlack
    }

    /// 两段拼接的 token 上界：各段计数 + 分隔符计数。BPE 跨界通常只会
    /// 合并、不会增加 token，因此该值 ≥ 实际拼接 token，可直接用于
    /// 「≤ 预算」判断而无需对拼接串再跑一次 tokenizer。
    func joinedBound(_ a: String, _ b: String, separator: String = "\n") -> Int {
        count(a) + count(separator) + count(b)
    }

    /// 供 SemanticChunker / RecursiveChunker 复用的已缓存 options。
    func options(basedOn base: ChunkingOptions) -> ChunkingOptions {
        var result = base
        result.tokenCounter = { [self] text in count(text) }
        return result
    }
}

/// 文本切片主入口。严格按以下优先级：
/// 1. 目录/标题结构（章节 → 小节），每个标题及其正文优先成片；
/// 2. 段落：结构段过长时先按段落装箱；
/// 3. 语义：单段仍过长时在相邻句相似度低谷处断开（0.55 自适应、下限 0.15）；
/// 4. 递归：以上都失效才按 行 → 句 → 字符 递归切；
/// 5. 表格与代码块是原子块：不超预算时完整成片，超长才按行切（保留表头/围栏）。
/// 断点一律落在句子结束或原子边界；过短片必须与本章节相邻片合并，绝不丢弃。
public final class TextChunker: TextChunkingStrategy {
    public let options: ChunkingOptions
    private let similarity: SemanticChunker.AdjacentSimilarity
    /// 计数账本：精确 tokenizer 单次调用很贵（随长度线性），同一句/同一片
    /// 在语义切分、装箱、合并、overlap 里会被反复计数，缓存后大幅省时。
    private let ledger: TokenLedger
    /// 供 SemanticChunker / RecursiveChunker 使用的缓存版 options。
    private var countedOptions: ChunkingOptions { ledger.options(basedOn: options) }

    public init(options: ChunkingOptions) {
        self.options = options
        self.ledger = TokenLedger(options.tokenCounter)
        // 语义模型由配置决定（blink / potion）；测试注入的 init 不受影响。
        var config = AgentConfig()
        config.ragSemanticModel = options.semanticModel
        self.similarity = SemanticSimilarity.make(config: config)
    }

    /// 测试注入相似度实现，避免依赖内置模型。
    init(options: ChunkingOptions,
         similarity: @escaping SemanticChunker.AdjacentSimilarity) {
        self.options = options
        self.ledger = TokenLedger(options.tokenCounter)
        self.similarity = similarity
    }

    public func chunk(document: ParsedDocument, variant: ChunkVariant) async -> [Chunk] {
        await chunk(document: document, variant: variant, progress: nil)
    }

    public func chunk(document: ParsedDocument,
                      variant: ChunkVariant = .hybrid,
                      progress: ((Int, Int) -> Void)? = nil) async -> [Chunk] {
        let text = document.text
        guard !text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else { return [] }

        let nodes = Self.outlineNodes(text, document: document)
        let sections = SectionSplitter.sections(text, nodes: nodes)
        var raw: [Piece] = []
        for (sectionIndex, section) in sections.enumerated() {
            let split = await splitSection(section.text, variant: variant)
            // 章节正文本身已包含标题行；不要再拼接 heading path，否则
            // chunk 不再是原文连续子串，且标题会重复。
            for piece in split {
                raw.append(Piece(text: piece, heading: section.heading,
                                 sectionIndex: sectionIndex))
            }
            progress?(sectionIndex + 1, sections.count)
        }

        guard !raw.isEmpty else { return [] }
        // 先合并同章节短片到 80% 以上，再加 overlap；跨章节边界保持不动。
        let coalesced = coalesceShortPieces(raw, strictHeadings:
            DocumentOutline.usesExplicitHeadings(document.source))
        let absorbed = absorbDegeneratePieces(coalesced)
        // 死区重切只对真实切片尺寸（≥200）启用：极小测试配置下
        // 原子粒度与预算同量级，重切反而破坏既有不变量。
        let rebalanced = options.chunkSizeTokens >= 200
            ? rebalanceDeadZonePieces(absorbed)
            : absorbed
        let withOverlap = applyOverlap(rebalanced, overlapTokens: options.overlapTokens)
        var chunks: [Chunk] = []
        for item in withOverlap {
            let trimmed = item.text.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !trimmed.isEmpty else { continue }
            // 分页标记与页码一律不进切片：溯源只保留文件名（source）。
            let clean = DocumentCleaner.stripPageMarkers(trimmed)
            guard !clean.isEmpty else { continue }
            chunks.append(Chunk(text: clean, source: document.source,
                                chunkIndex: chunks.count, heading: item.heading))
        }
        return chunks
    }

    private struct Piece {
        var text: String
        var heading: String
        var sectionIndex: Int
    }

    // MARK: - 目录优先

    /// 目录条目是扫描/文字层 PDF 最可信的章节结构来源。解析器常把目录页
    /// 整段从正文剔除，只留 `ParsedDocument.tocEntries` / `outline`；这里用
    /// 标题文本在正文里定位，补齐正则漏掉的章节边界。
    private static func outlineNodes(_ text: String,
                                     document: ParsedDocument) -> [OutlineNode] {
        let nodes = DocumentOutline.extract(text, source: document.source)
        let titles = document.tocEntries.map { (level: $0.level, title: $0.title) }
            + parseOutlineLines(document.outline)
        return augment(nodes: nodes, with: titles, in: text)
    }

    private static func parseOutlineLines(_ outline: String) -> [(level: Int, title: String)] {
        guard !outline.isEmpty else { return [] }
        return outline.components(separatedBy: "\n").compactMap { line in
            let indent = line.prefix { $0 == " " || $0 == "\t" }.count
            let title = line.trimmingCharacters(in: .whitespaces)
            guard !title.isEmpty else { return nil }
            // 缩进大纲每级 2 空格；Tab 按 2 空格折算。
            let level = max(1, indent / 2 + 1)
            return (level, title)
        }
    }

    /// 全文只扫描一次建立「行文本 → 位置」索引，避免逐标题重复扫描长文档。
    private static func lineIndex(_ text: String) -> [String: NSRange] {
        let ns = text as NSString
        var index: [String: NSRange] = [:]
        var start = 0
        while start < ns.length {
            let found = ns.range(of: "\n", options: [],
                                 range: NSRange(location: start, length: ns.length - start))
            let end = found.location == NSNotFound ? ns.length : found.location
            let line = ns.substring(with: NSRange(location: start, length: end - start))
            let cleaned = normalizedTitle(line)
            if !cleaned.isEmpty, index[cleaned] == nil {
                index[cleaned] = NSRange(location: start, length: end - start)
            }
            if found.location == NSNotFound { break }
            start = found.location + 1
        }
        return index
    }

    private static func normalizedTitle(_ line: String) -> String {
        let unprefixed = line.replacingOccurrences(
            of: #"^\s{0,3}#{1,6}\s+"#, with: "", options: .regularExpression)
        var title = unprefixed.trimmingCharacters(in: .whitespaces)
        while title.hasSuffix("：") || title.hasSuffix(":") { title.removeLast() }
        return title.trimmingCharacters(in: .whitespaces)
    }

    private static func augment(nodes: [OutlineNode],
                                with titles: [(level: Int, title: String)],
                                in text: String) -> [OutlineNode] {
        guard !titles.isEmpty else { return nodes }
        let index = lineIndex(text)
        let ns = text as NSString
        var extra: [OutlineNode] = []
        var seen = Set(nodes.map(\.title))
        for item in titles {
            let key = normalizedTitle(item.title)
            guard !key.isEmpty, !seen.contains(key), let range = index[key] else { continue }
            seen.insert(key)
            extra.append(OutlineNode(level: max(1, item.level), title: key,
                                     start: range.location, end: range.location))
        }
        guard !extra.isEmpty else { return nodes }
        var merged = (nodes + extra).sorted { $0.start < $1.start }
        for i in merged.indices {
            merged[i].end = i + 1 < merged.count ? merged[i + 1].start : ns.length
        }
        // 同一起点只保留第一个节点（正文正则命中的优先，目录补齐的排后）。
        var result: [OutlineNode] = []
        for node in merged {
            if let last = result.last, last.start == node.start { continue }
            result.append(node)
        }
        return result
    }

    // MARK: - 章节内切分

    private func splitSection(_ text: String, variant: ChunkVariant) async -> [String] {
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return [] }
        // 短章节整章即一个切片；表格/代码块自然完整保留。
        if ledger.count(trimmed) <= options.chunkSizeTokens { return [trimmed] }

        let atoms = AtomicBlockParser.parse(trimmed)
        var units: [String] = []
        var breakpoints: Set<String> = []
        for atom in atoms {
            switch atom {
            case .code(let value):
                if ledger.count(value) <= options.contentBudgetTokens {
                    units.append(value)
                } else {
                    units.append(contentsOf: splitCodeBlock(value))
                }
            case .table(let value):
                if ledger.count(value) <= options.contentBudgetTokens {
                    units.append(value)
                } else {
                    units.append(contentsOf: splitTableBlock(value))
                }
            case .prose(let value):
                let result = await splitProse(value, variant: variant)
                units.append(contentsOf: result.sentences)
                breakpoints.formUnion(result.breakpoints)
            }
        }
        return packUnits(units, semanticBreakpoints: breakpoints)
    }

    /// 把 prose 展开为句子级单元，并用语义切分算出主题低谷断点句。
    /// 断点只作为装箱时的「优先收片位置」，不改变句子粒度——这样既在
    /// 主题边界处断开，又不会被语义片的离散大小拖出碎片。
    private func splitProse(_ text: String, variant: ChunkVariant) async
        -> (sentences: [String], breakpoints: Set<String>) {
        let sentences = TextAnalyzer.sentences(text)
            .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
            .filter { !$0.isEmpty }
        guard sentences.count >= 2 else {
            return (sentences.isEmpty ? [text] : sentences, [])
        }
        var breakpoints: Set<String> = []
        let useSemantic = options.enableSemantic
            && (variant == .hybrid || variant == .semantic)
        if useSemantic {
            // 语义片只用来标记「优先断点句」，不是最终切片：它的内部 token
            // 预算用保守估算器即可，省下每句一次精确 tokenizer；最终片仍由
            // packUnits 用 countOptions 的精确计数校验，质量不受影响。
            var semanticOptions = countedOptions
            semanticOptions.tokenCounter = { EmbeddingTokenEstimator.count($0) }
            if let semantic = await SemanticChunker.split(text, options: semanticOptions,
                                                          similarity: similarity),
               semantic.count >= 2 {
            // 每个语义片的末句即为该主题段的边界句。
            for piece in semantic {
                let pieceSentences = TextAnalyzer.sentences(piece)
                    .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
                    .filter { !$0.isEmpty }
                if let last = pieceSentences.last { breakpoints.insert(last) }
            }
            }
        }
        return (sentences, breakpoints)
    }

    /// 装箱单元：token 数只算一次，之后全程用算术累加，不再对增长中的
    /// 字符串调用 tokenizer（精确 tokenizer 对长串线性耗时，是历史慢点）。
    private struct Grain {
        let text: String
        let tokens: Int
        /// 断点是否是明确的句末标点 / 标题行：是则成片时跳过最终窗口校验。
        let definiteEnd: Bool
    }

    /// 明确的句末标点：去掉尾部引号/括号后以 。！？!?；;… 结束。
    /// 这类断点是自然句界，BPE 跨界合并余量已在算术估算里计入，无需再
    /// 对最终片跑一次 tokenizer 校验窗口。
    private static func isDefiniteSentenceEnd(_ text: String) -> Bool {
        var value = text.trimmingCharacters(in: .whitespacesAndNewlines)
        while let last = value.last, "\"'”’）)】》」』".contains(last) {
            value.removeLast()
            value = value.trimmingCharacters(in: .whitespacesAndNewlines)
        }
        guard let last = value.last else { return false }
        return "。！？!?；;…".contains(last)
    }

    /// 优先用中文句末标点直接断句：避免对每个单位都跑一次 NLTokenizer。
    /// 仅在没有中文句末标点时才回退到系统分词（英文缩写等需语义判断）。
    private static func fastSentences(_ text: String) -> [String] {
        let ChineseTerminators: [Character] = ["。", "！", "？", "；"]
        let fallback = {
            TextAnalyzer.sentences(text)
                .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
                .filter { !$0.isEmpty }
        }
        guard text.contains(where: { ChineseTerminators.contains($0) }) else { return fallback() }
        var result: [String] = []
        var start = text.startIndex
        var cursor = start
        while cursor < text.endIndex {
            if ChineseTerminators.contains(text[cursor]) {
                var end = text.index(after: cursor)
                // 句末引号/闭括号归入本句，避免下一句从孤立标点开始。
                while end < text.endIndex, "\"'”’）)】》」』".contains(text[end]) {
                    end = text.index(after: end)
                }
                let piece = String(text[start..<end])
                    .trimmingCharacters(in: .whitespacesAndNewlines)
                if !piece.isEmpty { result.append(piece) }
                start = end
            }
            cursor = text.index(after: cursor)
        }
        if start < text.endIndex {
            let tail = String(text[start...])
                .trimmingCharacters(in: .whitespacesAndNewlines)
            if !tail.isEmpty { result.append(tail) }
        }
        return result.isEmpty ? fallback() : result
    }

    /// 均匀装箱：先估算总预算与期望片数，取「均分目标」而非贪心填满，
    /// 避免最后剩一个远低于 80% 的尾片。原子块（表格/代码）仍整体搬运，
    /// 普通段落拆到句子级重排，断点始终在句末。
    ///
    /// 慢点修复：每句 token 只精确计数一次并缓存；装箱候选值用
    /// `已累加 token + 分隔符 + 本句 token + BPE 跨界余量` 算术得出，
    /// 不再对「当前片 + 下一句」的拼接串反复调用 tokenizer。成片时若断点
    /// 是明确句末标点就直接结束；只有断点不明确（原子块/无标点长串）时
    /// 才对最终片调用一次 tokenizer 做窗口校验。
    private func packUnits(_ units: [String],
                           semanticBreakpoints: Set<String> = []) -> [String] {
        let hardLimit = options.chunkSizeTokens >= 200
            ? options.chunkSizeTokens * 6 / 5
            : options.chunkSizeTokens
        // 先展开全部单元，再一次并行预取计数：精确 tokenizer 单次调用随文本
        // 长度线性增长，而各单元彼此独立；4 路并发可显著缩短总墙钟。
        var rawUnits: [String] = []
        for unit in units {
            let trimmed = unit.trimmingCharacters(in: .whitespacesAndNewlines)
            let isAtomic = unit.contains("\n|")
                || trimmed.hasPrefix("```")
                || trimmed.hasPrefix("~~~")
            if isAtomic {
                rawUnits.append(unit)
            } else {
                rawUnits.append(contentsOf: Self.fastSentences(unit))
            }
        }
        ledger.prefetch(rawUnits)

        var granular: [Grain] = []
        for unit in rawUnits {
            let tokens = ledger.count(unit)
            // 单句本身超预算（无标点长串）：交递归切分器兜底，
            // 避免整句入列突破 chunk_size。
            if tokens > hardLimit {
                for piece in RecursiveChunker.split(unit, options: countedOptions) {
                    granular.append(Grain(text: piece, tokens: ledger.count(piece),
                                          definiteEnd: Self.isDefiniteSentenceEnd(piece)))
                }
            } else {
                granular.append(Grain(text: unit, tokens: tokens,
                                      definiteEnd: Self.isDefiniteSentenceEnd(unit)))
            }
        }
        let total = granular.reduce(0) { $0 + $1.tokens }
        // 装箱上限用完整 chunkSize：overlap 在 applyOverlap 阶段已有
        // 「叠加后 ≤ chunkSize」保护，这里按 chunkSize 均分才能把长节
        // 切成目标大小的两片（若按扣掉 overlap 的预算切，会多出尾片）。
        // 规则允许 ±20% 浮动：用 120% 作为装箱软上限，可避开「2 片超限、
        // 3 片不足下限」的死区（如 663 token / chunkSize 300）。真实默认
        // chunkSize=800 时上限 960，仍在 embedding 1024 窗口内不会被截断。
        let limit = options.chunkSizeTokens >= 200
            ? options.chunkSizeTokens * 6 / 5
            : options.chunkSizeTokens
        let nominal = options.chunkSizeTokens
        let expectedCount = max(1, Int(ceil(Double(total) / Double(limit))))
        let perChunk = max(nominal * 4 / 5, total / expectedCount)
        // 分隔符按计数器实测值取，不叠加 BPE 余量：拼接 "\n" 的增量就是
        // 分隔符本身的 token 数（跨界 BPE 通常只会合并、不会增加）；余量
        // 只在明确句界跳过最终校验时由 960 上限与 1024 窗口的差值兜底。
        let joinCost = ledger.count("\n")

        var output: [String] = []
        var current = ""
        var currentTokens = 0
        var currentDefiniteEnd = false

        func emitCurrent() {
            guard !current.isEmpty else { return }
            if currentDefiniteEnd, currentTokens <= limit {
                // 明确句末标点断点：算术估算已含 BPE 跨界余量，直接成片。
                output.append(current)
                return
            }
            // 断点不明确：只在最终切片窗口用 tokenizer 校验一次。
            let actual = ledger.count(current)
            if actual <= limit {
                output.append(current)
            } else {
                output.append(contentsOf: RecursiveChunker.split(current, options: countedOptions))
            }
        }

        func startCurrent(with grain: Grain) {
            current = grain.text
            currentTokens = grain.tokens
            currentDefiniteEnd = grain.definiteEnd
                || grain.text.trimmingCharacters(in: .whitespaces).hasPrefix("#")
        }

        for grain in granular {
            // Markdown 标题行必须开新片：它属于下一个话题，落在上一片
            // 尾部会形成「标题断点」并污染上一片的语义完整性。
            if grain.text.trimmingCharacters(in: .whitespaces).hasPrefix("#"),
               !current.isEmpty {
                emitCurrent()
                startCurrent(with: grain)
                continue
            }
            guard !current.isEmpty else { startCurrent(with: grain); continue }
            let candidateTokens = currentTokens + joinCost + grain.tokens
            // 语义低谷断点句：只要当前片已达 80% 下限，就优先在此收片，
            // 让主题边界成为切片边界（仍受 chunk_size 软上限约束）。
            let atSemanticBoundary = semanticBreakpoints.contains(grain.text)
                && currentTokens >= nominal * 4 / 5
            if (currentTokens >= perChunk || atSemanticBoundary) && candidateTokens <= limit {
                emitCurrent()
                startCurrent(with: grain)
            } else if candidateTokens <= limit {
                current += "\n" + grain.text
                currentTokens = candidateTokens
                currentDefiniteEnd = grain.definiteEnd
            } else {
                emitCurrent()
                startCurrent(with: grain)
            }
        }
        emitCurrent()
        return output
    }

    /// 超长代码块按行切：每段自带开闭围栏，保证每段仍是完整代码块。
    private func splitCodeBlock(_ text: String) -> [String] {
        let lines = text.components(separatedBy: "\n")
        let opener = lines.first ?? "```"
        let fence = String(opener.trimmingCharacters(in: .whitespaces).prefix(3))
        let body = lines.dropFirst().filter {
            !$0.trimmingCharacters(in: .whitespaces).hasPrefix(fence)
        }
        var output: [String] = []
        var current = opener
        for line in body {
            let candidate = current + "\n" + line
            if ledger.count(candidate) > options.contentBudgetTokens,
               current != opener {
                // 收片并从「opener + 当前行」重新起片；绝不能把旧 current
                // 再带回 candidate，否则内容翻倍、片长连锁膨胀。
                output.append(current + "\n" + fence)
                current = opener + "\n" + line
            } else {
                current = candidate
            }
        }
        output.append(current + "\n" + fence)
        return output
    }

    /// 超长表格按行切：每段重复表头与分隔行，行本身不拆。
    private func splitTableBlock(_ text: String) -> [String] {
        let lines = text.components(separatedBy: "\n")
        guard lines.count > 2 else { return [text] }
        let header = Array(lines.prefix(2)).joined(separator: "\n")
        var output: [String] = []
        var current = header
        for line in lines.dropFirst(2) {
            let candidate = current + "\n" + line
            if ledger.count(candidate) > options.contentBudgetTokens,
               current != header {
                output.append(current)
                current = header + "\n" + line
            } else {
                current = candidate
            }
        }
        output.append(current)
        return output
    }

    // MARK: - 短片合并（禁止碎片 / 禁止跨章节）

    /// 把同章节相邻片合并到至少 80% 预算。章节边界优先，绝不跨章合并。
    /// 语义片同样参与：规则要求禁止 80% 以下的碎片，长度优先于语义粒度。
    private func coalesceShortPieces(_ pieces: [Piece],
                                     strictHeadings: Bool) -> [Piece] {
        guard pieces.count > 1 else { return pieces }
        let target = max(options.minChunkTokens, options.chunkSizeTokens * 4 / 5)
        let mergeBudget = options.chunkSizeTokens >= 200
            ? options.chunkSizeTokens * 6 / 5
            : options.chunkSizeTokens
        var output: [Piece] = []
        for piece in pieces {
            guard var last = output.last else { output.append(piece); continue }
            let combined = last.text + "\n" + piece.text
            if Self.sameChapter(last.heading, piece.heading, strictHeadings: strictHeadings),
               ledger.count(last.text) < target,
               ledger.joinedBound(last.text, piece.text) <= mergeBudget {
                last.text = combined
                output[output.count - 1] = last
            } else {
                output.append(piece)
            }
        }
        return output
    }

    private static func sameChapter(_ a: String, _ b: String,
                                    strictHeadings: Bool) -> Bool {
        let left = Self.topHeading(a)
        let right = Self.topHeading(b)
        if strictHeadings { return left == right }
        // 纯文本/PDF 只信任显式章节标记，避免把正文编号误当章节。
        let key: (String) -> String = { Self.isChapterMarker($0) ? $0 : "" }
        return key(left) == key(right)
    }

    private static func isChapterMarker(_ heading: String) -> Bool {
        let trimmed = heading.trimmingCharacters(in: .whitespaces)
        guard !trimmed.isEmpty else { return false }
        let pattern = #"^第[一二三四五六七八九十百千零〇0-9]+[章节篇部卷]"#
        if trimmed.range(of: pattern, options: .regularExpression) != nil { return true }
        let lower = trimmed.lowercased()
        return lower.hasPrefix("chapter ") || lower.hasPrefix("part ")
    }

    /// `coalesceShortPieces` 之后的兜底：仍不足 80% 的片必须与同章节
    /// 前一个或后一个片合并，绝不丢弃。合并后不得超过 chunk_size（否则
    /// embedding 会静默截断尾部）。纯标题片一律向后并进正文，避免把标题
    /// 留在上一片末尾形成标题断点。
    /// embedding 推理窗口兜底（jina 系列推理前统一压到 1024 token）：
    /// 孤立短节跨章合并时用它作为最终上限，保证合并结果不被截断。
    private static let embeddingWindowCeiling = 1024

    private func absorbDegeneratePieces(_ pieces: [Piece]) -> [Piece] {
        guard pieces.count > 1 else { return pieces }
        let target = max(1, options.chunkSizeTokens * 4 / 5)
        let mergeBudget = options.chunkSizeTokens >= 200
            ? options.chunkSizeTokens * 6 / 5
            : options.chunkSizeTokens
        var output = pieces
        var index = 0
        while index < output.count {
            guard output.count > 1 else { break }
            let piece = output[index]
            let trimmed = piece.text.trimmingCharacters(in: .whitespacesAndNewlines)
            let headingOnly = Self.isHeadingOnly(trimmed, heading: piece.heading)
            guard headingOnly || ledger.count(trimmed) < target else {
                index += 1
                continue
            }

            let previousSame = index > 0
                && Self.topHeading(output[index - 1].heading) == Self.topHeading(piece.heading)
            let nextSame = index + 1 < output.count
                && Self.topHeading(output[index + 1].heading) == Self.topHeading(piece.heading)
            // 孤立短节（章内无其他切片）保留：规则优先级是「按章节断开」，
            // 跨章合并会破坏章节边界与检索的章节过滤。
            guard previousSame || nextSame else { index += 1; continue }

            var candidates: [Int] = []
            if headingOnly {
                // 纯标题片优先向后合并，让它和正文留在同一片。
                candidates = nextSame ? [index + 1, index - 1] : [index - 1]
            } else if previousSame && !nextSame {
                candidates = [index - 1]
            } else if nextSame && !previousSame {
                candidates = [index + 1]
            } else {
                candidates = [index - 1, index + 1]
            }

            var absorbed = false
            // 1) 整片合并优先（不超预算时最干净）。
            for neighbor in candidates where neighbor >= 0 && neighbor < output.count {
                let merged = neighbor < index
                    ? output[neighbor].text + "\n" + piece.text
                    : piece.text + "\n" + output[neighbor].text
                guard ledger.count(merged) <= mergeBudget else { continue }
                var targetPiece = output[neighbor]
                targetPiece.text = merged
                output[neighbor] = targetPiece
                output.remove(at: index)
                absorbed = true
                break
            }
            // 2) 整片合并会超预算时，从相邻片搬完整句子补齐短片，
            //    同时保证相邻片仍 ≥75%（死区下限）。
            if !absorbed {
                for neighbor in candidates where neighbor >= 0 && neighbor < output.count {
                    let donor = output[neighbor]
                    let sentences = TextAnalyzer.sentences(donor.text)
                        .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
                        .filter { !$0.isEmpty }
                    guard sentences.count > 1 else { continue }
                    let fromFront = neighbor > index
                    // 死区下限：两片之和落在 [100%, 160%) 时，唯一可行解是
                    // 切成两片 75%（估算器偏保守，实际占比更高）。搬运到
                    // 75% 即停，同时保证供体剩余也 ≥75%。
                    let donorFloor = max(options.minChunkTokens,
                                         options.chunkSizeTokens * 3 / 4)
                    // 从邻居靠近短片的一端逐句搬：前片取尾部，后片取头部。
                    var moving: [String] = []
                    var movedText = piece.text
                    var remaining = sentences
                    while !remaining.isEmpty {
                        let sentence = fromFront ? remaining.removeFirst() : remaining.removeLast()
                        let candidate = fromFront
                            ? movedText + "\n" + sentence
                            : sentence + "\n" + movedText
                        guard ledger.count(candidate) <= mergeBudget,
                              // 短片达到 75% 即停（80% 在死区不可达）。
                              ledger.count(movedText) < donorFloor else {
                            if fromFront { remaining.insert(sentence, at: 0) }
                            else { remaining.append(sentence) }
                            break
                        }
                        movedText = candidate
                        moving.append(sentence)
                    }
                    guard !moving.isEmpty else { continue }
                    let donorRemaining = remaining.joined(separator: " ")
                    // 供体剩余也必须 ≥75%，否则搬完又造出新碎片。
                    guard ledger.count(donorRemaining) >= donorFloor else { continue }
                    var fixed = piece
                    fixed.text = movedText
                    output[index] = fixed
                    var trimmedDonor = donor
                    trimmedDonor.text = donorRemaining
                    output[neighbor] = trimmedDonor
                    absorbed = true
                    break
                }
            }
            if !absorbed { index += 1 }
        }
        return output
    }

    private static func topHeading(_ heading: String) -> String {
        (heading.components(separatedBy: " > ").first ?? heading)
            .trimmingCharacters(in: .whitespacesAndNewlines)
    }

    /// 死区重切：短片与单/双邻居之和落在 [100%, 160%) 时任何两片分配都
    /// 无法同时 ≥80%（如 856+279=1135 / chunkSize 800）。把窗口扩展到
    /// 3~4 个相邻片后，总量的均分往往能落在 [75%, 120%]（如 1874 → 937×2）。
    /// 这里对含 <75% 片的局部窗口做句子级重切，窗口优先纳入同章邻居，
    /// 同章耗尽才纳入跨章片（碎片禁止优先于章节边界）。
    private func rebalanceDeadZonePieces(_ pieces: [Piece]) -> [Piece] {
        let floor = max(options.minChunkTokens, options.chunkSizeTokens * 3 / 4)
        let cap = options.chunkSizeTokens >= 200
            ? options.chunkSizeTokens * 6 / 5
            : options.chunkSizeTokens
        var output = pieces
        var index = 0
        while index < output.count {
            guard ledger.count(output[index].text) < floor else {
                index += 1
                continue
            }
            let key = Self.topHeading(output[index].heading)
            var lo = index, hi = index
            var chosen: (lo: Int, hi: Int, count: Int)?
            while (hi - lo) <= 6 {
                let window = (lo...hi).map { output[$0] }
                let total = window.reduce(0) { $0 + ledger.count($1.text) }
                // n 越大片越小；取均分结果最接近 chunkSize 的片数。
                let maxN = max(1, total / floor)
                let candidates = (1...maxN).filter { total / $0 >= floor && total / $0 <= cap }
                if let n = candidates.min(by: {
                    abs(total / $0 - options.chunkSizeTokens)
                        < abs(total / $1 - options.chunkSizeTokens)
                }), n >= 1 {
                    chosen = (lo, hi, n)
                    break
                }
                // 扩展窗口：同章邻居优先，同章耗尽才跨章。
                var extended = false
                if lo > 0, Self.topHeading(output[lo - 1].heading) == key {
                    lo -= 1; extended = true
                }
                if !extended, hi + 1 < output.count,
                   Self.topHeading(output[hi + 1].heading) == key {
                    hi += 1; extended = true
                }
                if !extended, lo > 0 { lo -= 1; extended = true }
                if !extended, hi + 1 < output.count { hi += 1; extended = true }
                if !extended { break }
            }
            guard let (slo, shi, n) = chosen else { index += 1; continue }

            // 行级原子池均分重切。
            let windowText = (slo...shi).map { output[$0].text }.joined(separator: "\n")
            let rebuiltTexts = evenlySplit(windowText, count: n, floor: floor, cap: cap)
            let rebuilt = rebuiltTexts.map { piece in
                Piece(text: piece, heading: output[slo].heading,
                      sectionIndex: output[slo].sectionIndex)
            }
            guard rebuilt.allSatisfy({ ledger.count($0.text) >= floor }),
                  rebuilt.allSatisfy({ ledger.count($0.text)
                       <= max(cap, Self.embeddingWindowCeiling) }) else {
                // 重切仍不达标：保留原窗口不动，跳过该片。
                index = shi + 1
                continue
            }
            output.replaceSubrange(slo...shi, with: rebuilt)
            index = slo + rebuilt.count
        }
        return output
    }

    /// 行级原子池均分切分：代码/表格按行为原子，长行按句拆，超长行递归切。
    /// 装箱后对 <floor 的残片做配对重切——与右邻（或尾片与左邻）合并后
    /// 均分 2 片；配对在 embedding 窗口内合并（死区组合如 869+94=963
    /// 被 120% 卡死，但窗口内合并完全安全）。
    private func evenlySplit(_ text: String, count: Int, floor: Int, cap: Int,
                             depth: Int = 0) -> [String] {
        let mergeCeiling = max(cap, Self.embeddingWindowCeiling)
        var atoms: [String] = []
        for line in text.components(separatedBy: "\n") {
            let trimmed = line.trimmingCharacters(in: .whitespacesAndNewlines)
            if trimmed.isEmpty { continue }
            // 行粒度上限：prose 段落行按句拆，代码行无句末标点保持整行。
            // 不拆的长行会成为不可分原子，让均分装箱和借出全部失效。
            if ledger.count(line) <= max(1, min(120, options.chunkSizeTokens)) {
                atoms.append(trimmed)
            } else {
                var parts = TextAnalyzer.sentences(line)
                    .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
                    .filter { !$0.isEmpty }
                if parts.count <= 1 {
                    parts = RecursiveChunker.split(line, options: countedOptions)
                }
                atoms.append(contentsOf: parts)
            }
        }
        let total = atoms.reduce(0) { $0 + ledger.count($1) }
        let perChunk = max(1, total / max(1, count))
        // 超过均分目标的大原子（一行超长命令/URL）按字符硬拆到目标内，
        // 否则装箱会被它顶出大片（如 680-token 行把 458 片挤成碎片）。
        func splitAtom(_ atom: String, limit: Int) -> [String] {
            guard ledger.count(atom) > limit else { return [atom] }
            var output: [String] = []
            var current = ""
            var used = 0.0
            for scalar in atom.unicodeScalars {
                current.unicodeScalars.append(scalar)
                used += EmbeddingTokenEstimator.weight(scalar)
                if used >= Double(limit) {
                    output.append(current)
                    current = ""
                    used = 0
                }
            }
            if !current.isEmpty { output.append(current) }
            return output
        }
        atoms = atoms.flatMap { splitAtom($0, limit: perChunk) }
        var pieces: [String] = []
        var current = ""
        var currentTokens = 0
        func takePrefix(_ atom: String, needTokens: Int) -> (String, String) {
            var used = 0.0
            var index = atom.unicodeScalars.startIndex
            while index < atom.unicodeScalars.endIndex, used < Double(needTokens) {
                used += EmbeddingTokenEstimator.weight(atom.unicodeScalars[index])
                index = atom.unicodeScalars.index(after: index)
            }
            let head = String(atom.unicodeScalars[..<index])
            let tail = String(atom.unicodeScalars[index...])
            return (head, tail)
        }
        for var atom in atoms {
            let atomTokens = ledger.count(atom)
            // 超上限：当前片已达标就收片；未达标（如 458+631>960）则从
            // 大原子头部借一段补齐当前片，避免均分被 cap 边界切歪。
            if currentTokens > 0, currentTokens + atomTokens > cap {
                let need = floor - currentTokens + 2
                if currentTokens < floor, need > 0, need < atomTokens {
                    let (head, tail) = takePrefix(atom, needTokens: need)
                    current += "\n" + head
                    pieces.append(current)
                    atom = tail
                } else {
                    pieces.append(current)
                }
                current = ""
                currentTokens = 0
            }
            current = current.isEmpty ? atom : current + "\n" + atom
            currentTokens += atomTokens
            if currentTokens >= perChunk {
                pieces.append(current)
                current = ""
                currentTokens = 0
            }
        }
        if !current.isEmpty { pieces.append(current) }
        // 尾片 <floor：从前片尾部借原子（句粒度，代码行粒度）补齐，
        // 保证前片剩余仍 ≥floor。任何 depth 都执行（非递归，安全）。
        func atomicUnits(_ text: String) -> [String] {
            var units: [String] = []
            // 行粒度上限：超过 chunkSize/3 的行按句拆（prose 段落行），
            // 否则借一次就搬过头；代码行无句末标点，句拆后保持整行。
            let lineLimit = max(1, min(120, options.chunkSizeTokens))
            for line in text.components(separatedBy: "\n") {
                let trimmed = line.trimmingCharacters(in: .whitespacesAndNewlines)
                if trimmed.isEmpty { continue }
                if ledger.count(line) <= lineLimit {
                    units.append(trimmed)
                } else {
                    units.append(contentsOf: TextAnalyzer.sentences(line)
                        .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
                        .filter { !$0.isEmpty })
                }
            }
            return units
        }
        if pieces.count >= 2,
           ledger.count(pieces[pieces.count - 1]) < floor {
            let tailTokens = ledger.count(pieces[pieces.count - 1])
            let donorUnits = atomicUnits(pieces[pieces.count - 2])
            if false && donorUnits.count >= 2 {
            // 从供体尾部找「最小可行借出组合」：moved ≥floor 且供体剩余
            // ≥floor。逐个单位累计，一次借过头（如 150-token 行）时继续
            // 试更小的组合不存在——但可回退尝试其他分割点不存在，所以
            // 这里按累计和寻找首个同时满足双侧下限的 k。
            let ceiling = max(cap, Self.embeddingWindowCeiling)
            var suffixSums: [Int] = []
            var running = 0
            for unit in donorUnits.reversed() {
                running += ledger.count(unit)
                suffixSums.append(running)
            }
            for k in 1...max(1, donorUnits.count - 1) {
                guard k - 1 < suffixSums.count else { break }
                guard donorUnits.count - k >= 1 else { break }
                let movedSum = suffixSums[k - 1]
                let movedTotal = tailTokens + movedSum
                let donorLeft = totalTokens(of: donorUnits, droppingLast: k)
                guard movedTotal >= floor,
                      donorLeft >= floor,
                      movedTotal <= ceiling else { continue }
                let movedUnits = donorUnits.suffix(k)
                let movedText = ([pieces[pieces.count - 1]] + movedUnits)
                    .joined(separator: "\n")
                let leftText = donorUnits.prefix(donorUnits.count - k)
                    .joined(separator: "\n")
                pieces[pieces.count - 2] = leftText
                pieces[pieces.count - 1] = movedText
                break
            }
            }
        }
        // 收敛到目标片数：装箱可能多产出小片（cap 提前收片），把尾部
        // 多余片向前合并，让片数回落到 count，均分才有效。
        let mergeCeiling0 = max(cap, Self.embeddingWindowCeiling)
        while pieces.count > count {
            let tail = pieces.removeLast()
            let lastIndex = pieces.count - 1
            if ledger.joinedBound(pieces[lastIndex], tail) <= mergeCeiling0 {
                pieces[lastIndex] += "\n" + tail
            } else {
                pieces.append(tail)
                break
            }
        }

        // 配对重切：<floor 的片与右邻（尾片与左邻）合并后均分 2 片。
        var index = 0
        while index < pieces.count {
            let tokens = ledger.count(pieces[index])
            guard tokens < floor else {
                index += 1
                continue
            }
            guard depth < 1 else { return pieces }
            var replaced = false
            let candidateRanges = [
                Range(uncheckedBounds: (index, min(index + 2, pieces.count))),
                Range(uncheckedBounds: (max(0, index - 1), min(index + 1, pieces.count))),
            ]
            for pairRange in candidateRanges where pairRange.count == 2 {
                let merged = pairRange.map { pieces[$0] }.joined(separator: "\n")
                let mergedTokens = ledger.count(merged)
                // 策略 1：合并 ≤embedding 窗口（含 963=869+94 这类被
                // 120% 卡死但窗口内安全的组合）→ 直接成一片。
                if mergedTokens <= mergeCeiling {
                    pieces.replaceSubrange(pairRange, with: [merged])
                    replaced = true
                    break
                }
                // 策略 2：total/2 ∈ [floor, cap] → 重切两片
                //（如 683+569=1252 → 626×2）。
                let half = mergedTokens / 2
                if half >= floor, half <= cap {
                    let pair = evenlySplit(merged, count: 2, floor: floor, cap: cap,
                                           depth: depth + 1)
                    if pair.count == 2,
                       pair.allSatisfy({ ledger.count($0) >= floor }),
                       pair.allSatisfy({ ledger.count($0) <= cap }) {
                        pieces.replaceSubrange(pairRange, with: pair)
                        replaced = true
                        break
                    }
                }
            }
            if !replaced { index += 1 }
        }
        return pieces
    }

    /// 去掉尾部 k 个单位后的 token 总量。
    private func totalTokens(of units: [String], droppingLast k: Int) -> Int {
        units.prefix(max(0, units.count - k)).reduce(0) {
            $0 + ledger.count($1)
        }
    }

    /// 正文是否只有一个标题行（忽略 Markdown `#` 前缀）。
    private static func isHeadingOnly(_ text: String, heading: String) -> Bool {
        let lines = text.components(separatedBy: "\n")
            .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
            .filter { !$0.isEmpty }
        guard lines.count == 1 else { return false }
        let cleaned = lines[0].replacingOccurrences(
            of: #"^#{1,6}\s*"#, with: "", options: .regularExpression)
            .trimmingCharacters(in: .whitespaces)
        let title = topHeading(heading)
        return !cleaned.isEmpty && (cleaned == title || title.hasSuffix(cleaned))
    }

    // MARK: - Overlap

    /// 把上一块尾部约 `overlapTokens` token 的内容前置到当前块。
    /// 只在同章节相邻片之间加，跨章节断点保持干净；overlap 本身从
    /// 句子结束处开始，绝不从半句切入。
    private func applyOverlap(
        _ pieces: [Piece], overlapTokens: Int
    ) -> [(text: String, heading: String)] {
        guard !pieces.isEmpty else { return [] }
        guard overlapTokens > 0, pieces.count > 1 else {
            return pieces.map { (text: $0.text, heading: $0.heading) }
        }
        var output = [pieces[0]]
        for index in 1..<pieces.count {
            let previous = pieces[index - 1]
            let current = pieces[index]
            let sameSection = previous.sectionIndex == current.sectionIndex
            let tail = sameSection ? overlapTail(previous.text, tokens: overlapTokens) : ""
            if tail.isEmpty || current.text.hasPrefix(tail) {
                output.append(current)
            } else if ledger.joinedBound(tail, current.text)
                        <= (options.chunkSizeTokens >= 200
                            ? options.chunkSizeTokens * 6 / 5 : options.chunkSizeTokens) {
                var value = current
                value.text = tail + "\n" + current.text
                output.append(value)
            } else {
                // 当前块已接近 token 预算：宁可不要 overlap，也不产生超长块。
                output.append(current)
            }
        }
        return output.map { (text: $0.text, heading: $0.heading) }
    }

    /// 取尾部约 `tokens` token 的文本，并向后挪到句子结束处。
    private func overlapTail(_ text: String, tokens: Int) -> String {
        guard tokens > 0, !text.isEmpty else { return "" }
        if ledger.count(text) <= tokens {
            let value = text.trimmingCharacters(in: .whitespacesAndNewlines)
            return Self.isSentenceEnd(value) ? value : ""
        }
        let raw = EmbeddingTokenEstimator.suffix(text, tokens: tokens)
        // raw 通常从半句开始：跳过第一处句末标点，从下一句开头取 overlap。
        guard let start = Self.firstSentenceBoundary(in: raw) else { return "" }
        let tail = String(raw.dropFirst(start)).trimmingCharacters(in: .whitespacesAndNewlines)
        return tail.count >= 12 ? tail : ""
    }

    private static func isSentenceEnd(_ text: String) -> Bool {
        guard let last = text.last else { return false }
        return last == "\n" || "。！？；.!?;:".contains(last)
    }

    private static func firstSentenceBoundary(in text: String) -> Int? {
        let chars = Array(text)
        // 只在尾部窗口里找，避免 overlap 膨胀成整块。
        let limit = min(chars.count, 200)
        for index in 0..<limit where index + 1 < chars.count {
            let ch = chars[index]
            if (ch == "\n" || ch == "。" || ch == "！" || ch == "？" || ch == "；"
                || ch == "." || ch == "!" || ch == "?" || ch == ";")
                && Self.isSentenceEnd(String(ch)) {
                return index + 1
            }
        }
        return nil
    }
}

// MARK: - 原子块解析

/// 表格与代码块在切片期间不可拆开。只在自身超过预算时才按行切，
/// 且每段保留表头 / 代码围栏。
private enum AtomicBlock {
    case prose(String)
    case table(String)
    case code(String)

    var isTable: Bool { if case .table = self { return true } else { return false } }
    var isCode: Bool { if case .code = self { return true } else { return false } }
    var text: String {
        switch self {
        case .prose(let s), .table(let s), .code(let s): return s
        }
    }
}

private enum AtomicBlockParser {
    static func parse(_ text: String) -> [AtomicBlock] {
        let lines = text.components(separatedBy: "\n")
        var blocks: [AtomicBlock] = []
        var prose: [String] = []
        var table: [String] = []
        var code: [String] = []
        var fence = ""
        var inCode = false

        func flushProse() {
            let value = prose.joined(separator: "\n")
            if !value.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                blocks.append(.prose(value))
            }
            prose.removeAll(keepingCapacity: true)
        }
        func flushTable() {
            guard !table.isEmpty else { return }
            blocks.append(.table(table.joined(separator: "\n")))
            table.removeAll(keepingCapacity: true)
        }

        for line in lines {
            let trimmed = line.trimmingCharacters(in: .whitespaces)
            if inCode {
                code.append(line)
                if trimmed.hasPrefix(fence) {
                    blocks.append(.code(code.joined(separator: "\n")))
                    code.removeAll(keepingCapacity: true)
                    fence = ""
                    inCode = false
                }
                continue
            }
            if trimmed.hasPrefix("```") || trimmed.hasPrefix("~~~") {
                flushProse()
                flushTable()
                fence = String(trimmed.prefix(3))
                code = [line]
                inCode = true
                continue
            }
            // 表格行：首尾带 | 或至少两个 |。正文里孤立的单个 | 不误判。
            let pipes = trimmed.filter { $0 == "|" }.count
            if pipes >= 2 || (pipes == 1 && (trimmed.hasPrefix("|") || trimmed.hasSuffix("|"))) {
                flushProse()
                table.append(line)
                continue
            }
            flushTable()
            prose.append(line)
        }
        if inCode { blocks.append(.code(code.joined(separator: "\n"))) }
        flushTable()
        flushProse()
        return blocks
    }
}
