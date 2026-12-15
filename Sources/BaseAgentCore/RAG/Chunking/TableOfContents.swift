import Foundation

// MARK: - 目录页条目

/// 目录页（TOC）里的单条记录。与正文标题不同，它自带印刷页码与排版层级，
/// 是扫描/文字层 PDF 最可信的章节结构来源。
public struct TOCEntry: Sendable, Equatable {
    public var title: String
    public var level: Int
    /// 目录里印刷的页码（不是 PDF 物理页序）。
    public var printedPage: Int?
    /// 该条目所在的 PDF 物理页（1 起）。
    public var pdfPage: Int?
    /// 在原始逐行文本中的行号，供调用方把目录页正文从内容里摘掉。
    public var lineIndex: Int
    public var indent: Int

    public init(title: String, level: Int, printedPage: Int?,
                pdfPage: Int?, lineIndex: Int, indent: Int = 0) {
        self.title = title
        self.level = level
        self.printedPage = printedPage
        self.pdfPage = pdfPage
        self.lineIndex = lineIndex
        self.indent = indent
    }
}

/// 目录页解析：在 `DocumentCleaner` 的 OCR 清洗（会把无句末标点的行
/// 一路黏成一行）**之前**，把「标题 + 点线/空白 + 页码」逐行还原成结构。
///
/// 典型事故（2026-12-09 实测「未来能源：我们能做些什么.pdf」）：原始文本层
/// 前 20 页有 105 条 `前言 ......... 10` 式目录行，其中 93 条总长 >90 字符，
/// 旧的 `PlainTextStructure` 以整行长度 ≤90 为准全部跳过，目录块判定失败，
/// 清洗后整页目录黏成一行，最终 `documents.chapters` 只剩 2 个节点。
public enum TableOfContents {

    public struct Result: Sendable {
        public var entries: [TOCEntry]
        /// 判定为目录行的原始行号（含目录块内夹的空行），供正文剔除。
        public var tocLineIndices: Set<Int>
    }

    /// 「标题 + 点线/连续空白 + 页码」。限制的是**标题**长度，不是整行长度：
    /// 点线本身可能有上百字符，是排版填充而非标题内容。
    private static let dotLeaderPattern =
        #"^(\S.{0,78}?)[ \t\u00A0\u3000.．·…‥⋯_—\-]{2,}(\d{1,4})[ \t]*$"#
    private static let wideSpacePattern =
        #"^(\S.{0,78}?)[ \t]{3,}(\d{1,4})[ \t]*$"#
    private static let pageMarkerPattern = #"^<!--\s*page\s+(\d+)\s*-->$"#

    private static let trimChars = CharacterSet(charactersIn: " \t\u{00A0}\u{3000}.．·…‥⋯_-—")

    /// 单行是否为目录条目；返回去掉点线填充后的标题与印刷页码。
    public static func parseLine(_ raw: String) -> (title: String, page: Int)? {
        let line = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !line.isEmpty else { return nil }
        let ns = line as NSString
        let range = NSRange(location: 0, length: ns.length)
        for pattern in [dotLeaderPattern, wideSpacePattern] {
            guard let regex = RegexCache.shared.regex(pattern),
                  let match = regex.firstMatch(in: line, options: [], range: range),
                  match.numberOfRanges >= 3 else { continue }
            let title = ns.substring(with: match.range(at: 1))
                .trimmingCharacters(in: trimChars)
            guard title.count >= 2, !title.allSatisfy({ $0.isNumber }),
                  let page = Int(ns.substring(with: match.range(at: 2))) else { continue }
            return (title, page)
        }
        return nil
    }

    public static func isTOCLine(_ raw: String) -> Bool {
        parseLine(raw) != nil
    }

    /// 从带 `<!-- page N -->` 标记的原始逐行文本里解析目录页。
    /// - `maxPDFPages`：只在前 N 个物理页里找目录，避免正文里的「…… 42」
    ///   被当成目录；`minRun`：连续命中数阈值，低于它视为偶发噪声行。
    public static func parse(_ raw: String, maxPDFPages: Int = 20,
                             minRun: Int = 3) -> Result {
        let lines = raw.components(separatedBy: "\n")
        var found: [Int: (title: String, page: Int)] = [:]
        var pages = [Int](repeating: 1, count: lines.count)
        var currentPage = 1
        for (index, rawLine) in lines.enumerated() {
            let trimmed = rawLine.trimmingCharacters(in: .whitespacesAndNewlines)
            if let marker = pageNumber(trimmed) {
                currentPage = marker
            }
            pages[index] = currentPage
            guard currentPage <= maxPDFPages,
                  !DocumentCleaner.isPageMarker(trimmed),
                  // 目录标题常是问句或以冒号收尾；只排除陈述句正文。
                  !DocumentOutline.hasProsePunctuation(trimmed),
                  let hit = parseLine(trimmed) else { continue }
            found[index] = hit
        }

        // 连续命中段（中间允许夹 ≤1 行空行/页眉）才算目录块。
        var runs: [[Int]] = []
        var run: [Int] = []
        func flush() {
            if run.count >= minRun { runs.append(run) }
            run.removeAll()
        }
        for index in lines.indices {
            if found[index] != nil {
                run.append(index)
            } else if lines[index].trimmingCharacters(in: .whitespaces).isEmpty,
                      let last = run.last, found[last] != nil {
                run.append(index)
            } else {
                flush()
            }
        }
        flush()

        var entries: [TOCEntry] = []
        var indices = Set<Int>()
        var previousLevel = 1
        for runIndices in runs {
            for index in runIndices {
                indices.insert(index)
                guard let hit = found[index] else { continue }
                let rawLine = lines[index]
                let indent = rawLine.prefix { $0 == " " || $0 == "\t" || $0 == "\u{3000}" }
                    .reduce(0) { $0 + ($1 == "\u{3000}" ? 2 : 1) }
                // 禁止层级跳级：目录缩进不稳定时逐级下降，不凭空造出 level 4。
                let inferred = level(for: hit.title, indent: indent)
                let levelValue = min(inferred, previousLevel + 1)
                previousLevel = levelValue
                entries.append(TOCEntry(title: hit.title, level: levelValue,
                                        printedPage: hit.page,
                                        pdfPage: pages[index],
                                        lineIndex: index, indent: indent))
            }
        }
        return Result(entries: entries, tocLineIndices: indices)
    }

    private static func pageNumber(_ line: String) -> Int? {
        guard let regex = RegexCache.shared.regex(pageMarkerPattern),
              let match = regex.firstMatch(
                in: line, options: [],
                range: NSRange(location: 0, length: (line as NSString).length)) else {
            return nil
        }
        return Int((line as NSString).substring(with: match.range(at: 1)))
    }

    /// 目录条目层级：编号体系优先，其次按缩进。
    public static func level(for title: String, indent: Int) -> Int {
        let lowered = title.lowercased()
        // 中文「第X章/卷/部/篇」判 L1、「第X节」判 L2（项目既有约定：章为顶层）。
        // 用「第X」后的标记字判断，而非 contains("节")——后者会把「节奏」等
        // 普通词误判成节标题。
        if chineseStructuralMarker(title) == "节" { return 2 }
        if title.range(of: #"^第[一二三四五六七八九十百千零〇0-9]+[章节篇部卷]"#,
                       options: .regularExpression) != nil { return 1 }
        if lowered.hasPrefix("chapter") || lowered.hasPrefix("part") { return 1 }
        if lowered.hasPrefix("section") { return 2 }
        if title.range(of: #"^[一二三四五六七八九十]+[、.．]"#,
                       options: .regularExpression) != nil { return 2 }
        if title.range(of: #"^[（(][一二三四五六七八九十\d]{1,3}[)）]"#,
                       options: .regularExpression) != nil { return 3 }
        if let match = title.range(of: #"^\d+(?:\.\d+)+"#, options: .regularExpression) {
            return min(4, title[match].split(separator: ".").count)
        }
        if title.range(of: #"^\d+[、.．]"#, options: .regularExpression) != nil { return 2 }
        return max(1, min(4, indent / 2 + 1))
    }

    /// 中文结构性标题的层级标记字（卷/部/篇/章/节），无则 nil。
    /// 只认「第X」开头且紧跟标记字的形态，避免把含「节」的正文句当标题。
    private static func chineseStructuralMarker(_ title: String) -> String? {
        guard let match = title.range(
            of: #"^第[一二三四五六七八九十百千零〇0-9]+([章节篇部卷])"#,
            options: .regularExpression) else { return nil }
        // marker 是该正则第 1 捕获组；用字符扫描取「第…」后的第一个结构字。
        let prefix = String(title[..<match.upperBound])
        return prefix.last.map { String($0) }
    }

    /// 从**已清洗并缓存**的 Markdown 里还原印刷目录。
    /// 旧版 `.ocr` 清洗会把「标题 ...... 页码」逐行黏成一大行、点线压成 `……`，
    /// 但页码通常还在。实测《未来能源》缓存里仍有 108 段可还原条目。
    /// 只在文档前部扫描，避免正文里的「…… 42」被当成目录。
    public static func parseMerged(_ text: String,
                                   maxScanCharacters: Int = 30_000,
                                   minEntries: Int = 3) -> [TOCEntry] {
        let prefix = String(text.prefix(maxScanCharacters))
        guard let regex = RegexCache.shared.regex(
            #"([^…\n]{2,80}?)\s*…{1,}\s*(\d{1,4})(?=\s|$)"#) else { return [] }
        let ns = prefix as NSString
        var candidates: [(title: String, page: Int)] = []
        regex.enumerateMatches(
            in: prefix, options: [],
            range: NSRange(location: 0, length: ns.length)) { match, _, _ in
            guard let match, match.numberOfRanges >= 3 else { return }
            var title = ns.substring(with: match.range(at: 1))
            // 上一条页码会黏在下一条标题前面；顺手去掉 Markdown 标题前缀与编号残渣。
            title = title.replacingOccurrences(
                of: #"^\s*(?:#{1,6}\s+)?(?:\d{1,4}\s*)?[、.:：,，·—\-]*"#,
                with: "", options: .regularExpression)
            title = title.trimmingCharacters(in: .whitespacesAndNewlines)
            title = title.components(separatedBy: .whitespaces)
                .filter { !$0.isEmpty }.joined(separator: " ")
            // 目录页标题行常与第一条条目黏在一起（「目录前言 …… 10」）。
            if title.hasPrefix("目录") { title = String(title.dropFirst(2)) }
            title = title.trimmingCharacters(in: CharacterSet(
                charactersIn: " 　\t、.:：,，·—-"))
            guard title.count >= 2, title.count <= 60,
                  !DocumentOutline.isNoiseTitle(title),
                  !DocumentOutline.hasProsePunctuation(title),
                  let page = Int(ns.substring(with: match.range(at: 2))) else { return }
            candidates.append((title, page))
        }
        // 印刷目录页码单调递增；跳变的段落多半是正文里偶发的「…… 数字」。
        var seen = Set<String>()
        var entries: [TOCEntry] = []
        var lastPage = 0
        for candidate in candidates {
            guard candidate.page >= lastPage else { continue }
            let key = candidate.title.lowercased()
            guard seen.insert(key).inserted else { continue }
            lastPage = candidate.page
            entries.append(TOCEntry(
                title: candidate.title,
                level: level(for: candidate.title, indent: 0),
                printedPage: candidate.page, pdfPage: nil,
                lineIndex: entries.count, indent: 0))
        }
        return entries.count >= minEntries ? entries : []
    }

    /// 生成 `ParsedDocument.outline` 的缩进文本（每级 2 空格）。
    /// 不做「减最小层级」归一化：绝对层级要能经 `OutlineResolver.flatten`
    /// 原样还原，否则全是 level 2 的表格/幻灯片目录会被压平成 level 1。
    public static func outlineText(_ entries: [TOCEntry]) -> String {
        outlineText(entries.map { (level: $0.level, title: $0.title) })
    }

    public static func outlineText(_ entries: [(level: Int, title: String)]) -> String {
        entries.map {
            String(repeating: "  ", count: max(0, min(5, max(1, $0.level) - 1))) + $0.title
        }.joined(separator: "\n")
    }

    /// 把解析器产出的结构化标题（Office / HTML / EPUB / Markdown / OCR 还原）
    /// 统一成目录条目，让所有格式走同一条 `toc` 候选链路。
    public static func entries(from outline: [OutlineEntry]) -> [TOCEntry] {
        outline.enumerated().map { index, item in
            TOCEntry(title: item.title, level: item.level, printedPage: nil,
                     pdfPage: nil, lineIndex: index, indent: 0)
        }
    }
}
