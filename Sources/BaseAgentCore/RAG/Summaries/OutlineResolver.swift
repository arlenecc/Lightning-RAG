import Foundation
import CryptoKit

/// 大纲择优：
/// - 解析器自带大纲（EPUB 目录 / Office 标题）先逐条锚定到 Markdown；
/// - 锚定率、层级、噪声、正文覆盖率综合评分；
/// - 解析器完全无法锚定时必须回退正则大纲；
/// - 胜者同时用于 digest / chapters / 章节切分。
public enum OutlineResolver {

    public struct Candidate: Sendable, Equatable {
        public var nodes: [OutlineNode]
        public var totalEntries: Int
        public var anchoredEntries: Int
        public var noiseEntries: Int
        public var source: String
        public var score: Double

        public init(nodes: [OutlineNode], totalEntries: Int, anchoredEntries: Int,
                    noiseEntries: Int, source: String, score: Double) {
            self.nodes = nodes
            self.totalEntries = totalEntries
            self.anchoredEntries = anchoredEntries
            self.noiseEntries = noiseEntries
            self.source = source
            self.score = score
        }
    }

    /// - Parameters:
    ///   - preferParser: 结构化文档（Office/HTML/EPUB 等）的解析器标题更可信，
    ///     即使正则把列表项等伪标题识别得“更多”也应优先解析器；要求解析器条目
    ///     至少多数能锚定到正文，避免残缺目录覆盖正则结果。
    ///   - includeSections: 入库只需要 digest/chapters 时传 false，避免为整份
    ///     文档复制所有章节正文。
    public static func resolve(markdown: String, parsedOutline: String,
                               docName: String,
                               preferParser: Bool = false,
                               includeSections: Bool = true,
                               tocEntries: [TOCEntry] = []) -> ResolvedBookOutline {
        let regexNodes = DocumentOutline.extract(markdown, source: docName)
        let regexCandidate = makeCandidate(nodes: regexNodes,
                                           totalEntries: regexNodes.count,
                                           anchoredEntries: regexNodes.count,
                                           source: "regex", markdown: markdown)
        let parserCandidate = makeParserCandidate(parsedOutline, markdown: markdown)
        // 目录页/结构化目录（NCX、样式标题、h 标签）自带层级与页码，
        // 比「OCR 弱标题 + 正则」可靠；但仍需校验它不是一条都锚不上、
        // 也不是质量远低于其它候选的残缺目录。
        let tocCandidate = makeTOCCandidate(tocEntries, markdown: markdown)

        let parserIsMajority = parserCandidate.anchoredEntries > 0
            && parserCandidate.anchoredEntries * 2 > parserCandidate.totalEntries
        let useParser = parserCandidate.anchoredEntries > 0
            && ((preferParser && parserIsMajority)
                || parserCandidate.score >= regexCandidate.score)

        let bestOtherScore = max(regexCandidate.score, parserCandidate.score)
        let tocAnchored = tocCandidate.anchoredEntries > 0
        let parserHasMoreAnchors =
            parserCandidate.anchoredEntries > tocCandidate.anchoredEntries
        let useTOC = !tocCandidate.nodes.isEmpty
            && tocCandidate.score > 0
            // 完全锚不上、而解析器目录能锚上时，不用插值出来的伪章节边界。
            && (tocAnchored || !parserHasMoreAnchors)
            // 质量明显更差（噪声/重复过多）时让位给其它候选。
            && tocCandidate.score >= bestOtherScore * 0.5

        let chosen: Candidate
        if useTOC {
            chosen = tocCandidate
        } else if useParser {
            chosen = parserCandidate
        } else if !regexCandidate.nodes.isEmpty {
            chosen = regexCandidate
        } else if parserCandidate.anchoredEntries > 0 {
            chosen = parserCandidate
        } else {
            chosen = Candidate(nodes: [], totalEntries: 0, anchoredEntries: 0,
                               noiseEntries: 0, source: "none", score: 0)
        }

        // 目录页 OCR 可能漏印章号章节（9、柏林 → 11、圣路易斯 缺 10）：
        // 按编号连续性在正文中找回缺失章的起始行并补节点。
        let (completed, inserted) = insertMissingNumberedChapters(chosen.nodes,
                                                                  markdown: markdown)
        let repaired = repairTitles(completed, markdown: markdown)
        // 择优之后再统一去噪/去重：噪声条目不该靠「换个下一行」修好，
        // 直接剔除，避免目录页条目与正文标题重复出现。
        let cleaned = deduplicate(repaired.nodes.filter {
            !DocumentOutline.isNoiseTitle($0.title)
        })
        let sections = includeSections
            ? makeSections(cleaned, markdown: markdown)
            : []
        let lastPath = (docName as NSString).lastPathComponent
        // digest 是给模型看的目录摘要：只放 1~2 级骨架，避免深层小节
        // 把 4000 字符预算吃光；完整树始终保留在 chapters。
        let digestNodes = cleaned.filter { $0.level <= 2 }
        let digest = digestNodes.isEmpty
            ? "# 目录\n\n\(lastPath)"
            : "# 目录\n\n\(DocumentOutline.render(digestNodes))"
        let chaptersJSON = encodeChapters(cleaned)
        let precision = cleaned.isEmpty ? 0
            : max(0, 1 - min(1, Double(chosen.noiseEntries)
                             / Double(max(1, chosen.totalEntries))))
        let confidence: Double = chosen.source == "toc" ? 1.0
            : (chosen.source == "parser" ? 0.8 : 0.6)
        return ResolvedBookOutline(
            nodes: cleaned, sections: sections,
            source: cleaned.isEmpty ? "none" : chosen.source,
            digest: digest, chaptersJSON: chaptersJSON,
            hadRepairs: repaired.repaired || cleaned.count != repaired.nodes.count
                || inserted,
            quality: max(0, min(1, precision * confidence)))
    }

    /// 结构化格式的解析器大纲通常来自真实标题样式/目录结构，优先于正则。
    public static func prefersParserOutline(for docName: String) -> Bool {
        guard !docName.isEmpty else { return false }
        return DocumentProfile.defaultProfile(for: URL(fileURLWithPath: docName)) == .structured
    }

    /// 把持久化的 `chapters` JSON 还原成解析器大纲文本。
    ///
    /// `digest` 会为提示长度截断，`chapters` 保留完整章节树；摘要阶段应优先用它。
    public static func outlineText(fromChaptersJSON json: String) -> String? {
        guard let data = json.data(using: .utf8),
              let array = try? JSONSerialization.jsonObject(with: data) as? [[String: Any]],
              !array.isEmpty else { return nil }
        var lines: [String] = []
        lines.reserveCapacity(array.count)
        for item in array {
            guard let title = item["title"] as? String,
                  !title.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
                continue
            }
            let level = (item["level"] as? NSNumber)?.intValue ?? 1
            let indent = String(repeating: "  ", count: max(0, min(5, level - 1)))
            lines.append(indent + title)
        }
        return lines.isEmpty ? nil : lines.joined(separator: "\n")
    }

    /// 从持久化 `chapters` JSON 还原成目录页条目，供「只重建目录」复用：
    /// 页码与层级都在库里，不必重新 OCR 全文。
    public static func tocEntries(fromChaptersJSON json: String) -> [TOCEntry] {
        guard let data = json.data(using: .utf8),
              let array = try? JSONSerialization.jsonObject(with: data) as? [[String: Any]] else {
            return []
        }
        return array.compactMap { item in
            guard let title = item["title"] as? String,
                  !title.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
                return nil
            }
            let level = (item["level"] as? NSNumber)?.intValue ?? 1
            let page = (item["page"] as? NSNumber)?.intValue
            return TOCEntry(title: title, level: max(1, min(6, level)),
                            printedPage: page, pdfPage: nil,
                            lineIndex: 0, indent: 0)
        }
    }

    // MARK: - 质量评分

    public static func qualityScore(nodes: [OutlineNode], totalEntries: Int,
                                    anchoredEntries: Int, noiseEntries: Int,
                                    textLength: Int) -> Double {
        guard anchoredEntries > 0, totalEntries > 0 else { return 0 }
        let valid = nodes.filter {
            !$0.title.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                && $0.level >= 1 && $0.level <= 6
                && max(0, $0.end - $0.start) > 0
        }
        guard !valid.isEmpty else { return 0 }
        let anchor = min(1.0, Double(anchoredEntries) / Double(totalEntries))
        let noise = min(1.0, Double(noiseEntries) / Double(totalEntries))
        let depth = Double(min(4, valid.map(\.level).max() ?? 1))
        let span = valid.reduce(0) { $0 + max(0, $1.end - $1.start) }
        let coverage = textLength > 0
            ? min(1.0, Double(span) / Double(textLength))
            : 0
        // 旧公式线性奖励节点数，噪声大纲（120+ 条参考文献伪标题）必然胜出。
        // 改成饱和的数量收益 + 加重的噪声惩罚，让「干净但短」有机会赢。
        let countBenefit = sqrt(Double(min(valid.count, 80)))
        return countBenefit
            * (1 + anchor)
            * (1 + 0.15 * depth)
            * max(0.05, 1 - 1.5 * noise)
            * (0.6 + 0.4 * coverage)
    }

    /// 归一化标题后多出来的重复条目数（目录页 + 正文标题各一份是最常见于
    /// 扫描书的重复来源）。重复越多，候选质量越差。
    private static func duplicateCount(_ nodes: [OutlineNode]) -> Int {
        var seen = Set<String>()
        var duplicates = 0
        for node in nodes {
            let key = normalize(node.title)
            guard !key.isEmpty else { continue }
            if seen.contains(key) { duplicates += 1 } else { seen.insert(key) }
        }
        return duplicates
    }

    private static func makeCandidate(nodes: [OutlineNode], totalEntries: Int,
                                      anchoredEntries: Int, source: String,
                                      markdown: String) -> Candidate {
        let noise = nodes.filter {
            isBadTitle($0.title) || DocumentOutline.isNoiseTitle($0.title)
        }.count + duplicateCount(nodes)
        let score = qualityScore(nodes: nodes, totalEntries: totalEntries,
                                 anchoredEntries: anchoredEntries,
                                 noiseEntries: noise,
                                 textLength: (markdown as NSString).length)
        return Candidate(nodes: nodes, totalEntries: totalEntries,
                         anchoredEntries: anchoredEntries, noiseEntries: noise,
                         source: source, score: score)
    }

    // MARK: - 解析器大纲锚定

    private struct LineEntry {
        var location: Int
        var text: String
        var normalized: String
        var headingTitle: String?
    }

    private static func makeParserCandidate(_ outline: String,
                                            markdown: String) -> Candidate {
        let entries = flatten(outline)
        guard !entries.isEmpty else {
            return Candidate(nodes: [], totalEntries: 0, anchoredEntries: 0,
                             noiseEntries: 0, source: "parser", score: 0)
        }
        let lines = lineIndex(markdown)
        let textLength = (markdown as NSString).length
        var used = Set<Int>()
        var anchors: [(line: Int, level: Int, title: String)] = []
        var searchStart = 0

        for entry in entries {
            var found: Int?
            if searchStart < lines.count {
                for index in searchStart..<lines.count where !used.contains(index) {
                    if matches(entry.title, lines[index]) {
                        found = index
                        break
                    }
                }
            }
            if found == nil {
                for index in 0..<min(searchStart, lines.count) where !used.contains(index) {
                    if matches(entry.title, lines[index]) {
                        found = index
                        break
                    }
                }
            }
            guard let index = found else { continue }
            used.insert(index)
            anchors.append((index, entry.level, entry.title))
            searchStart = index + 1
        }

        anchors.sort { $0.line < $1.line }
        var nodes: [OutlineNode] = []
        for (offset, anchor) in anchors.enumerated() {
            let start = lines[anchor.line].location
            let end = offset + 1 < anchors.count
                ? min(lines[anchors[offset + 1].line].location, textLength)
                : textLength
            nodes.append(OutlineNode(level: max(1, min(6, anchor.level)),
                                     title: anchor.title, start: start, end: end))
        }
        let noise = entries.filter {
            isBadTitle($0.title) || DocumentOutline.isNoiseTitle($0.title)
        }.count + duplicateCount(nodes)
        let score = qualityScore(nodes: nodes, totalEntries: entries.count,
                                 anchoredEntries: anchors.count,
                                 noiseEntries: noise, textLength: textLength)
        return Candidate(nodes: nodes, totalEntries: entries.count,
                         anchoredEntries: anchors.count, noiseEntries: noise,
                         source: "parser", score: score)
    }

    // MARK: - 目录页候选

    /// 目录页条目按顺序锚定到 Markdown；找不到正文标题时按前后锚点插值，
    /// 保证每个节点都有合法区间（章节切分需要 start < end）。
    /// 目录条目锚不上正文时，在相邻锚点之间按目录顺序找一个尚未占用的
    /// 标题行（`#` 开头或 DocumentOutline 识别的标题）回填。这样边界落在
    /// 真实行首、body 取到该章正文，而不是插值出的行中间/文末 1 字符残片。
    /// 只回填确实存在的标题行；找不到仍返回 nil 交给行首插值兜底。
    private static func backfillTOCLineAnchors(_ anchors: [Int?],
                                               lines: [LineEntry],
                                               entries: [TOCEntry]) -> [Int?] {
        var result = anchors
        var used = Set(anchors.compactMap { $0 })
        for index in entries.indices where result[index] == nil {
            let previous = (0..<index).reversed().compactMap { result[$0] }.first
            let next = ((index + 1)..<entries.count).compactMap { result[$0] }.first
            let lower = (previous ?? -1) + 1
            let upper = min(lines.count, next ?? lines.count)
            guard upper > lower else { continue }
            for lineIndex in lower..<upper where !used.contains(lineIndex) {
                let line = lines[lineIndex]
                let isHeading = line.text.hasPrefix("#") || line.headingTitle != nil
                guard isHeading else { continue }
                result[index] = lineIndex
                used.insert(lineIndex)
                break
            }
        }
        return result
    }

    private static func makeTOCCandidate(_ entries: [TOCEntry],
                                         markdown: String) -> Candidate {
        guard entries.count >= 3 else {
            return Candidate(nodes: [], totalEntries: 0, anchoredEntries: 0,
                             noiseEntries: 0, source: "toc", score: 0)
        }
        let lines = lineIndex(markdown)
        let textLength = (markdown as NSString).length
        var anchors: [Int?] = []
        var searchStart = 0
        for entry in entries {
            let target = anchorKey(entry.title)
            var found: Int?
            if searchStart < lines.count {
                for index in searchStart..<lines.count {
                    if anchorMatches(target, lines[index]) {
                        found = index
                        break
                    }
                }
            }
            if let index = found { searchStart = index + 1 }
            anchors.append(found)
        }

        // 锚不上正文的目录条目：先在相邻锚点之间按目录顺序回填真实标题行，
        // 再把剩余插值点对齐到行首。旧实现直接用字符插值（且末条目钳到
        // textLength-1），边界落在行中间甚至只剩 1 字符，导致 body 串页或
        // 判空 → 摘要「（正文较短）」（实测《伊朗四千年》18% 章命中招）。
        let resolvedLines = backfillTOCLineAnchors(anchors, lines: lines, entries: entries)
        var locations: [Int] = []
        var lastLocation = -1
        for index in entries.indices {
            let base: Int
            if let lineIndex = resolvedLines[index] {
                base = lines[lineIndex].location
            } else {
                let previous = (0..<index).reversed().compactMap { resolvedLines[$0] }.first
                    .map { lines[$0].location } ?? 0
                let next = ((index + 1)..<entries.count).compactMap { resolvedLines[$0] }.first
                    .map { lines[$0].location } ?? textLength
                let step = max(1, (next - previous) / max(1, entries.count - index))
                let interpolated = min(max(0, textLength - 1), previous + step)
                base = lines.first(where: { $0.location >= interpolated })?.location ?? previous
            }
            // 严格递增：冲突时跳到下一个真实行首，绝不退回 +1 的字符偏移。
            let location: Int
            if base > lastLocation {
                location = base
            } else if let nextLine = lines.first(where: { $0.location > lastLocation }) {
                location = nextLine.location
            } else {
                location = lastLocation // 已到文末，末节点由下面 end=textLength 收口
            }
            locations.append(location)
            lastLocation = location
        }

        // 目录条目数可能远多于可用正文（例如 OCR/VLM 不可用时只剩数百字，
        // 但印刷目录有上百条）。此时插值会挤成零长度区间，qualityScore
        // 判 0 分把整份目录丢掉；这里保证每个节点至少 1 字符区间，
        // 目录树本身仍然有效，章节正文缺失由后续摘要阶段兜底。
        let nodes: [OutlineNode] = entries.enumerated().map { index, entry in
            let start = locations[index]
            let next = index + 1 < locations.count ? locations[index + 1] : textLength
            return OutlineNode(level: max(1, min(6, entry.level)),
                               title: entry.title,
                               start: start,
                               end: max(start + 1, next),
                               page: entry.printedPage)
        }
        let noise = entries.filter {
            isBadTitle($0.title) || DocumentOutline.isNoiseTitle($0.title)
        }.count + duplicateCount(nodes)
        let anchored = anchors.compactMap { $0 }.count
        // 印刷目录/NCX 本身是有序的权威结构：正文 OCR 失败时一条都锚不上，
        // 也不该被判 0 分而整份丢弃。给评分一个最低锚定记分，但
        // Candidate.anchoredEntries 仍保留真实值，供 resolve 的让位判定使用。
        let score = qualityScore(nodes: nodes, totalEntries: entries.count,
                                 anchoredEntries: max(1, anchored),
                                 noiseEntries: noise, textLength: textLength)
        return Candidate(nodes: nodes, totalEntries: entries.count,
                         anchoredEntries: anchored, noiseEntries: noise,
                         source: "toc", score: score)
    }

    private static func flatten(_ outline: String) -> [(level: Int, title: String)] {
        outline.components(separatedBy: "\n").compactMap { line in
            let trimmed = line.trimmingCharacters(in: .whitespaces)
            guard !trimmed.isEmpty, !trimmed.hasPrefix("…") else { return nil }
            let leading = line.prefix { $0 == " " || $0 == "\t" }.count
            let level = max(1, min(6, leading / 2 + 1))
            return (level, trimmed)
        }
    }

    private static func lineIndex(_ markdown: String) -> [LineEntry] {
        var entries: [LineEntry] = []
        var location = 0
        for raw in markdown.components(separatedBy: "\n") {
            let line = raw.hasSuffix("\r") ? String(raw.dropLast()) : raw
            let trimmed = line.trimmingCharacters(in: .whitespaces)
            entries.append(LineEntry(
                location: location,
                text: trimmed,
                normalized: normalize(trimmed),
                headingTitle: DocumentOutline.classify(trimmed)?.title))
            location += (raw as NSString).length + 1
        }
        return entries
    }

    private static func matches(_ parserTitle: String, _ line: LineEntry) -> Bool {
        let target = normalize(parserTitle)
        guard !target.isEmpty else { return false }
        if line.normalized == target { return true }
        // OCR/文本层常把章节标题与首段正文黏成一行（「前言时代的变化…」）：
        // 目录标题 ≥4 字时允许行首前缀匹配，让目录条目能锚定到真实正文位置。
        if target.count >= 4, line.normalized.hasPrefix(target) { return true }
        // 解析器目录可能只保留「引言」，Markdown 标题是「第一章 引言」；
        // 只对可识别为标题的行做包含匹配，避免命中正文句子。
        guard let heading = line.headingTitle else { return false }
        let candidate = normalize(heading)
        let shorter = min(candidate.count, target.count)
        guard shorter >= 2 else { return false }
        return candidate.hasPrefix(target) || target.hasPrefix(candidate)
    }

    private static func normalize(_ line: String) -> String {
        var text = line.trimmingCharacters(in: .whitespacesAndNewlines)
        if let range = text.range(of: #"^#{1,6}\s+"#, options: .regularExpression) {
            text.removeSubrange(range)
        } else if let range = text.range(of: #"^[-*•]\s+"#, options: .regularExpression) {
            text.removeSubrange(range)
        }
        text = text
            .replacingOccurrences(of: "\u{200B}", with: "")
            .replacingOccurrences(of: "\u{FEFF}", with: "")
        let collapsed = text
            .split(whereSeparator: { $0.isWhitespace })
            .joined(separator: " ")
            .lowercased()
        // 入库清洗会删除汉字之间的空格（OCR 常见的「新 中 新」），
        // 解析器大纲却保留原写法；比较标题时同步忽略，避免
        // 「第一章 概述」与「第一章概述」被误判为不同标题导致回退正则。
        return replace(cjkSpaceRegex, in: collapsed, with: "")
    }

    /// 锚定键：归一化后再去掉全部非字母/数字字符。
    /// 目录条目「1、加尔各答：…？」与正文「1 加尔各答…」「# 1 加尔各答」
    /// 归一化后仍不相等（顿号/空格/问号差异），VLM 转换的 PDF 正文几乎全部
    /// 锚不上（实测 28 章只锚上 10 章），剩余章节在前后锚点间均匀插值出
    /// 虚构边界，章节摘要因此串页（维也纳章混入伦敦/罗马句）。去掉标点后
    /// 这些形态全部一致。
    private static func anchorKey(_ line: String) -> String {
        normalize(line).filter { $0.isLetter || $0.isNumber }
    }

    /// 目录条目与正文行的锚定匹配。`target` 是条目锚定键，`line` 是正文行。
    /// - 相等：标准匹配；
    /// - 行前缀 ⊇ 条目（键长 ≥4）：行 = 目录标题 + 续文（标题与首段黏行）；
    /// - 行包含条目（键长 ≥8）：部标题与章节名同行（「发展 1、加尔各答…」）；
    /// - 条目前缀 ⊇ 行（键长 ≥4，且行可识别为标题）：页眉式截断标题
    ///   （「# 8 伊朗：为什么街道名称」≠ 目录全文「8、伊朗：…会随着革命运动而改变？」）。
    ///   截断行必须是标题行，避免把恰好以同段文字开头的正文句锚进目录。
    private static func anchorMatches(_ target: String, _ line: LineEntry) -> Bool {
        guard !target.isEmpty else { return false }
        let candidate = anchorKey(line.text)
        guard !candidate.isEmpty else { return false }
        if candidate == target { return true }
        if target.count >= 4, candidate.hasPrefix(target) { return true }
        if target.count >= 8, candidate.count >= 8, candidate.contains(target) {
            return true
        }
        if target.count >= 4, candidate.count >= 4, target.hasPrefix(candidate),
           line.headingTitle != nil {
            return true
        }
        return false
    }

    private static func replace(_ regex: NSRegularExpression, in text: String,
                                with template: String) -> String {
        let range = NSRange(text.startIndex..<text.endIndex, in: text)
        return regex.stringByReplacingMatches(in: text, options: [], range: range,
                                              withTemplate: template)
    }

    private static let cjkSpaceRegex = try! NSRegularExpression(
        pattern: #"(?<=[\u2E80-\u303F\u3040-\u30FF\u3400-\u4DBF\u4E00-\u9FFF\uAC00-\uD7AF\uF900-\uFAFF\uFF00-\uFFEF])[ ]+(?=[\u2E80-\u303F\u3040-\u30FF\u3400-\u4DBF\u4E00-\u9FFF\uAC00-\uD7AF\uF900-\uFAFF\uFF00-\uFFEF])"#)

    // MARK: - 保守修复

    /// 目录页 OCR 漏印章号章节的补齐：编号连续（「9、柏林」→「11、圣路易斯」
    /// 缺 10）时，在前一节点正文区间内找「10」开头的章节起始行（页眉截断标题
    /// 或「10、标题」普通行），插入节点并收紧前一节点的区间。实测《地址的故事》
    /// 目录页漏掉「10、佛罗里达州的好莱坞」，其正文被并进第 9 章参与摘要。
    /// 只在两侧条目都带编号、缺口 ≤4 时触发，避免对无编号目录造成误伤。
    static func insertMissingNumberedChapters(_ nodes: [OutlineNode],
                                              markdown: String) -> ([OutlineNode], Bool) {
        guard nodes.count >= 2 else { return (nodes, false) }
        let lines = lineIndex(markdown)
        var result = nodes
        var inserted = false
        var index = 0
        while index < result.count - 1 {
            let a = result[index]
            let b = result[index + 1]
            if let aNum = leadingNumber(a.title), let bNum = leadingNumber(b.title),
               bNum > aNum + 1, bNum - aNum <= 4,
               let found = findMissingChapterLine(number: aNum + 1, in: lines,
                                                  range: (a.start, b.start)) {
                result[index].end = found.location
                result.insert(OutlineNode(level: a.level, title: found.title,
                                          start: found.location, end: b.start,
                                          page: nil),
                              at: index + 1)
                inserted = true
            }
            index += 1
        }
        return (result, inserted)
    }

    /// 在行序列的字符区间内找指定编号的章节起始行。
    /// 普通行要求「10、」形态（数字后跟顿号），标题行（页眉截断）放宽为
    /// 「10 标题」；编号后至少再跟 4 个字母/数字，避免「10 年后…」这类
    /// 正文句被当成章节起点。
    private static func findMissingChapterLine(number: Int, in lines: [LineEntry],
                                               range: (start: Int, end: Int)) -> (location: Int, title: String)? {
        guard range.end > range.start else { return nil }
        let numberKey = String(number)
        for line in lines {
            guard line.location >= range.start, line.location < range.end else { continue }
            var text = line.text
            if let headingRange = text.range(of: #"^#{1,6}\s+"#, options: .regularExpression) {
                text.removeSubrange(headingRange)
            }
            text = text.trimmingCharacters(in: .whitespaces)
            guard text.count >= 4, text.count <= 80,
                  !isBadTitle(text), !DocumentOutline.isNoiseTitle(text) else { continue }
            let key = anchorKey(text)
            guard key.hasPrefix(numberKey) else { continue }
            guard key.dropFirst(numberKey.count).count >= 4 else { continue }
            let headingLike = line.headingTitle != nil
            let punctuated = text.hasPrefix("\(number)、") || text.hasPrefix("\(number).")
                || text.hasPrefix("\(number)．")
            guard headingLike || punctuated else { continue }
            return (line.location, text)
        }
        return nil
    }

    /// 标题开头的阿拉伯编号（「9、柏林」→ 9；「第 1 章」→ nil）。
    private static func leadingNumber(_ title: String) -> Int? {
        let trimmed = title.trimmingCharacters(in: .whitespaces)
        guard let match = leadingNumberRegex.firstMatch(
            in: trimmed,
            range: NSRange(trimmed.startIndex..<trimmed.endIndex, in: trimmed)),
            let range = Range(match.range(at: 1), in: trimmed) else { return nil }
        return Int(trimmed[range])
    }

    private static let leadingNumberRegex = try! NSRegularExpression(
        pattern: #"^(\d{1,3})[、.．,，:：]\s*"#)

    /// 按归一化标题保留首次出现（正文位置更早、更适合做章节边界）。
    private static func deduplicate(_ nodes: [OutlineNode]) -> [OutlineNode] {
        var seen = Set<String>()
        return nodes.filter { node in
            let key = normalize(node.title)
            guard !key.isEmpty else { return false }
            return seen.insert(key).inserted
        }
    }

    private static func repairTitles(_ nodes: [OutlineNode],
                                     markdown: String) -> (nodes: [OutlineNode], repaired: Bool) {
        var repaired = false
        let result = nodes.map { node -> OutlineNode in
            // 噪声条目直接交给上层剔除，不用下一行正文替换成新的伪标题。
            guard !DocumentOutline.isNoiseTitle(node.title) else { return node }
            guard isBadTitle(node.title) else { return node }
            let derived = firstPlausibleLine(after: node, markdown: markdown)
            var title = node.title.trimmingCharacters(in: .whitespacesAndNewlines)
            if !derived.isEmpty {
                if isDanglingMarker(title) {
                    title = "\(title) \(derived)"
                } else {
                    title = derived
                }
            } else if title.isEmpty {
                title = "未命名章节"
            }
            if title.count > 80 { title = String(title.prefix(80)) }
            if title != node.title { repaired = true }
            return OutlineNode(level: node.level, title: title,
                               start: node.start, end: node.end, page: node.page)
        }
        return (result, repaired)
    }

    private static func firstPlausibleLine(after node: OutlineNode,
                                           markdown: String) -> String {
        let ns = markdown as NSString
        let length = max(0, min(node.end, ns.length) - node.start)
        guard length > 0 else { return "" }
        let chunk = ns.substring(with: NSRange(location: node.start, length: length))
        guard let newline = chunk.firstIndex(of: "\n") else { return "" }
        let body = chunk[chunk.index(after: newline)...]
        for raw in body.components(separatedBy: "\n") {
            var line = raw.trimmingCharacters(in: .whitespaces)
            while let first = line.first, "-*•·".contains(first) {
                line.removeFirst()
                line = line.trimmingCharacters(in: .whitespaces)
            }
            if let range = line.range(of: #"^#{1,6}\s+"#, options: .regularExpression) {
                line.removeSubrange(range)
            }
            guard !line.isEmpty, line.count >= 2, line.count <= 60,
                  !line.contains("|"), !line.hasPrefix("http"),
                  !isBadTitle(line), !DocumentOutline.isNoiseTitle(line) else { continue }
            return line
        }
        return ""
    }

    private static func isBadTitle(_ title: String) -> Bool {
        let trimmed = title.trimmingCharacters(in: .whitespacesAndNewlines)
        if trimmed.isEmpty { return true }
        if DocumentOutline.isPageHeaderLine(trimmed) { return true }
        if DocumentOutline.isBareNumberTitle(trimmed) { return true }
        if DocumentOutline.looksLikeDateProse(trimmed) { return true }
        // 目录标题常是问句（「序言：为什么街道地址很重要？」），
        // 只把陈述句/分号视为正文，避免把合法目录条目算成噪声或强行改写。
        if DocumentOutline.hasProsePunctuation(trimmed) { return true }
        return isDanglingMarker(trimmed)
    }

    private static func isDanglingMarker(_ title: String) -> Bool {
        let trimmed = title.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return false }
        return danglingRegex.firstMatch(
            in: trimmed, range: NSRange(trimmed.startIndex..<trimmed.endIndex, in: trimmed)) != nil
    }

    private static let danglingRegex = try! NSRegularExpression(
        pattern: #"^(?:第[一二三四五六七八九十百千零〇0-9]+[章节篇部卷]|chapter|section|part|(?:chapter|section|part)\s+[0-9ivxlcdm.]+|[0-9]+(?:\.[0-9]+)*[、.．]?)$"#,
        options: [.caseInsensitive])

    // MARK: - 章节切分

    private static func makeSections(_ nodes: [OutlineNode],
                                     markdown: String) -> [BookSection] {
        // 目录里「序言 / 第一卷 / 第一章」常指同一处黏行标题，锚定后挤在
        // 几十字符内、body 空 → 摘要「（正文较短）」。这类别名节点的 end
        // 延伸到后方第一个有实质正文的节点起点，共享该章正文；节点数与顺序
        // 不变（检查点/摘要计数依赖它）。
        let effectiveEnds = expandAliasRanges(nodes, markdown: markdown)
        var stack: [(level: Int, title: String)] = []
        return nodes.enumerated().map { index, node in
            while let last = stack.last, last.level >= node.level {
                stack.removeLast()
            }
            stack.append((node.level, node.title))
            let heading = stack.map(\.title).joined(separator: " > ")
            let expanded = OutlineNode(level: node.level, title: node.title,
                                       start: node.start, end: effectiveEnds[index],
                                       page: node.page)
            let body = bodyAfterHeading(expanded, markdown: markdown)
            return BookSection(
                index: index, level: node.level, title: node.title,
                heading: heading, body: body,
                start: node.start, end: effectiveEnds[index],
                contentHash: contentHash(heading: heading, body: body))
        }
    }

    /// 把「区间极短且自身取不到正文」的别名节点，延伸到后方第一个有实质
    /// 正文的节点起点。只向前延伸、不缩短正常节点。
    private static func expandAliasRanges(_ nodes: [OutlineNode],
                                          markdown: String) -> [Int] {
        let ns = markdown as NSString
        var ends = nodes.map { $0.end }
        guard nodes.count >= 2 else { return ends }
        // 反复迭代到稳定：别名链（序言→第一卷→第一章）里前一个的扩展
        // 依赖后一个先被扩展，单遍会留下链首仍是空 body。
        for _ in 0..<nodes.count {
            var changed = false
            let bodies = nodes.enumerated().map { index, node -> String in
                bodyAfterHeading(
                    OutlineNode(level: node.level, title: node.title,
                                start: node.start, end: ends[index], page: node.page),
                    markdown: markdown)
            }
            for index in nodes.indices where bodies[index].count < 40 {
                let node = nodes[index]
                var target = ends[index]
                for next in (index + 1)..<nodes.count where bodies[next].count >= 80 {
                    let start = nodes[next].start
                    if start > ends[index] {
                        target = start
                        break
                    }
                }
                if target > ends[index] {
                    ends[index] = target
                    changed = true
                }
            }
            if !changed { break }
        }
        return ends
    }

    private static func bodyAfterHeading(_ node: OutlineNode, markdown: String) -> String {
        let ns = markdown as NSString
        let length = max(0, min(node.end, ns.length) - node.start)
        guard length > 0 else { return "" }
        let chunk = ns.substring(with: NSRange(location: node.start, length: length))
        // 真实锚定节点首行是标题，丢掉它；插值节点（start 落在行中间）没换行时
        // 不能判空——整段就是正文，保留它，避免摘要退化成「（正文较短）」。
        guard let newline = chunk.firstIndex(of: "\n") else {
            return chunk.trimmingCharacters(in: .whitespacesAndNewlines)
        }
        let firstLine = String(chunk[..<newline])
        // 融合标题：OCR 常把标题与首段正文黏成一行（「本地已知最早的文明对于…」），
        // 首行就是正文而非独立标题，丢掉它等于丢整章。仅当首行确实像独立标题
        // （# 开头、或以节点标题起头且剩余很短）时才丢弃。
        let trimmedFirst = firstLine.trimmingCharacters(in: .whitespacesAndNewlines)
        let titleKey = anchorKey(node.title)
        let firstKey = anchorKey(trimmedFirst)
        let looksLikeStandaloneHeading = trimmedFirst.hasPrefix("#")
            || (!titleKey.isEmpty && firstKey == titleKey)
            || (!titleKey.isEmpty && firstKey.hasPrefix(titleKey)
                && firstKey.count <= titleKey.count + 4)
        // 极小区间（别名节点，整段就是一行标题）丢首行会变空：保留整行，
        // 让摘要用标题本身生成「标题：标题」而非无信息的「（正文较短）」。
        let afterHeading = String(chunk[chunk.index(after: newline)...])
            .trimmingCharacters(in: .whitespacesAndNewlines)
        if looksLikeStandaloneHeading, afterHeading.isEmpty, chunk.count <= 80 {
            return chunk.trimmingCharacters(in: .whitespacesAndNewlines)
        }
        let body = looksLikeStandaloneHeading ? afterHeading : chunk
        return body.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    private static func contentHash(heading: String, body: String) -> String {
        let data = Data((heading + "\n" + body).utf8)
        return SHA256.hash(data: data).prefix(8)
            .map { String(format: "%02x", $0) }
            .joined()
    }

    private static func encodeChapters(_ nodes: [OutlineNode]) -> String {
        let array: [[String: Any]] = nodes.map { node in
            var item: [String: Any] = ["level": node.level, "title": node.title]
            if let page = node.page { item["page"] = page }
            return item
        }
        guard let data = try? JSONSerialization.data(withJSONObject: array, options: []),
              let text = String(data: data, encoding: .utf8) else { return "[]" }
        return text
    }
}
