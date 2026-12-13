import Foundation

/// 递归回退切片：段落 → 换行 → 句号 → 空格 → token 窗口。
/// 正文每片不超过 `contentBudgetTokens`（已为 overlap 预留预算），
/// 不负责 overlap（由 TextChunker 统一在最终阶段添加，避免重叠复合）。
struct RecursiveChunker {
    private static let separators = ["\n\n", "\n", "。", "！", "？", ". ", "! ", "? ", " ", ""]

    static func split(_ text: String, options: ChunkingOptions) -> [String] {
        guard !text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else { return [] }
        // 直接按分隔符层级递归：段落 → 换行 → 句末 → 词间 → 字符。
        // 不能再预先按 token 硬切——预切会把段落/句子从中间劈开，后续
        // 各层分隔符只能看到碎片，无法恢复自然边界（表格/代码也一样）。
        // 超长单行由最后一层 `splitByTokens` 处理，不会漏掉。
        // 按总预算估算片数，取均分目标：贪心填满会让尾片远低于 80%，
        // 而句子是离散单元、事后既拆不开也合不进（合并会超预算被 embedding
        // 截断）。均分从源头让每片都落在目标附近。
        let budget = options.contentBudgetTokens
        let total = options.tokenCounter(text)
        // 片数按 chunkSize（含 overlap 的完整预算）估算，而非扣掉 overlap 的
        // 正文预算——否则会多切一片，尾片低于 80%。目标仍不超过正文预算。
        let count = max(1, Int(ceil(Double(total) / Double(options.chunkSizeTokens))))
        let target = count > 1 ? max(options.chunkSizeTokens * 4 / 5,
                                     min(budget, total / count)) : budget
        let output = splitRecursive(text, separators: separators,
                                    options: options, depth: 0, target: target)
        return output.map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
            .filter { !$0.isEmpty }
    }

    private static func splitRecursive(_ text: String, separators: [String],
                                       options: ChunkingOptions, depth: Int,
                                       target: Int) -> [String] {
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return [] }
        let budget = options.contentBudgetTokens
        if options.tokenCounter(trimmed) <= budget {
            return [trimmed]
        }
        guard depth < separators.count else {
            return splitByTokens(trimmed, maxTokens: budget)
        }

        let sep = separators[depth]
        if sep.isEmpty {
            return splitByTokens(trimmed, maxTokens: budget)
        }
        guard trimmed.contains(sep) else {
            return splitRecursive(trimmed, separators: separators, options: options,
                                  depth: depth + 1, target: target)
        }

        let parts = componentsKeeping(trimmed, separator: sep)
        var chunks: [String] = []
        var current = ""

        func flush() {
            let value = current.trimmingCharacters(in: .whitespacesAndNewlines)
            if !value.isEmpty { chunks.append(value) }
            current = ""
        }

        for part in parts {
            let candidate = current + part
            if options.tokenCounter(candidate) <= budget {
                current = candidate
                // 达到均分目标即收片，不再贪心填满到预算上限。
                if options.tokenCounter(current) >= target { flush() }
                continue
            }
            flush()
            // 单个 part 仍然超限 → 用更细的分隔符继续递归。
            if options.tokenCounter(part) > budget {
                chunks.append(contentsOf: splitRecursive(part, separators: separators,
                                                         options: options, depth: depth + 1,
                                                         target: target))
            } else {
                current = part
                if options.tokenCounter(current) >= target { flush() }
            }
        }
        flush()
        return chunks
    }

    /// 按分隔符切分，但把分隔符保留在前一段末尾。
    /// 若直接 `components(separatedBy:)` 再拼回分隔符，最后一段会丢掉结尾的
    /// 句号/换行，切片就变成「半句」——这正是要求切片在句界断开时要避免的。
    private static func componentsKeeping(_ text: String, separator: String) -> [String] {
        guard !separator.isEmpty else { return [text] }
        var parts: [String] = []
        var start = text.startIndex
        while let range = text.range(of: separator, range: start..<text.endIndex) {
            parts.append(String(text[start..<range.upperBound]))
            start = range.upperBound
        }
        if start < text.endIndex {
            parts.append(String(text[start...]))
        }
        return parts
    }

    /// 按 token 预算硬切；到达预算时优先回退到自然句界，避免从半句断开。
    private static func splitByTokens(_ text: String, maxTokens: Int) -> [String] {
        guard !text.isEmpty else { return [] }
        let budget = max(1, maxTokens)
        var chunks: [String] = []
        var current = ""
        var used = 0.0
        for char in text {
            current.append(char)
            used += char.unicodeScalars.reduce(0.0) { $0 + EmbeddingTokenEstimator.weight($1) }
            if used >= Double(budget) {
                // 先在后半段找句末；找不到再全段找，宁可切小一点也不要
                // 从句子中间劈开（后半段可能是一整句长文本/表格行）。
                let breakIndex = lastNaturalBreak(in: current, minimumFraction: 0.5)
                let fallbackIndex = breakIndex > 0
                    ? breakIndex : lastNaturalBreak(in: current, minimumFraction: 0)
                if fallbackIndex > 0 {
                    let head = String(current.prefix(fallbackIndex))
                    let tail = String(current.dropFirst(fallbackIndex))
                    if !head.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                        chunks.append(head)
                    }
                    current = tail
                    used = tail.unicodeScalars.reduce(0.0) { $0 + EmbeddingTokenEstimator.weight($1) }
                } else {
                    chunks.append(current)
                    current = ""
                    used = 0
                }
            }
        }
        if !current.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            chunks.append(current)
        }
        return chunks
    }

    private static func lastNaturalBreak(in text: String,
                                         minimumFraction: Double) -> Int {
        let chars = Array(text)
        guard !chars.isEmpty else { return 0 }
        let lower = max(1, Int(Double(chars.count) * minimumFraction))
        var index = chars.count - 1
        while index >= lower {
            let ch = chars[index]
            if ch == "\n" || ch == "。" || ch == "！" || ch == "？" || ch == "；"
                || ch == "." || ch == "!" || ch == "?" || ch == ";" {
                return index + 1
            }
            index -= 1
        }
        return 0
    }
}
