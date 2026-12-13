import Foundation

// MARK: - 两阶段构建

/// wiki 构建阶段。draft = 基于每个文件的目录/章节摘要/全书摘要快速产出初稿，
/// 用户可尽快用上；refined = 读取全部文本切片细化、提升覆盖与质量。
public enum WikiBuildStage: String, Sendable, Equatable, Codable {
    case draft
    case refined
}

// MARK: - Wiki 词条模型

/// 一个 wiki 词条（一个 markdown 文件）的解析结果。
///
/// 字段与 FTS5 表 `wiki` 的列一一对应：`file_path` 存磁盘路径（检索命中后
/// 据此回读原文），`title/tags/links` 是高权重检索字段，`body` 是清洗后的
/// 正文（低权重字段）。
public struct WikiPageRecord: Sendable, Equatable {
    /// markdown 文件的绝对路径。
    public var filePath: String
    /// 标题：取 YAML frontmatter 的 title/name，缺省用文件名。
    public var title: String
    /// 标签：frontmatter 的 tags / aliases（别名同权并入）。
    public var tags: [String]
    /// 双链实体：正文里所有 [[目标]] 的目标名（含别名形式拆出的 target）。
    public var links: [String]
    /// 清洗后的正文（剥离 markdown 格式符号，保留可检索文本）。
    public var body: String
    /// frontmatter 的 description（生成 _index.md 用；不参与检索权重）。
    public var description: String
    /// 本词条蒸馏自的来源切片引用（frontmatter `source_chunks`）。
    /// 用于在 wiki 检索命中后精确定位回原文本切片，供双轨检索与气泡展示。
    public var sourceChunks: [WikiChunkRef]

    public init(filePath: String, title: String, tags: [String] = [],
                links: [String] = [], body: String = "", description: String = "",
                sourceChunks: [WikiChunkRef] = []) {
        self.filePath = filePath
        self.title = title
        self.tags = tags
        self.links = links
        self.body = body
        self.description = description
        self.sourceChunks = sourceChunks
    }
}

/// 一条 wiki 词条的来源切片引用。
/// `chunkID` 是 `chunks.id`（`<hashSource>_<chunkIndex>`），可在原文库按 id 精确定位；
/// `source` / `heading` 冗余保存，避免 reverse-lookup 以便气泡直接展示。
public struct WikiChunkRef: Sendable, Equatable, Codable {
    public var chunkID: String
    public var source: String
    public var heading: String

    public init(chunkID: String, source: String, heading: String = "") {
        self.chunkID = chunkID
        self.source = source
        self.heading = heading
    }

    /// frontmatter 编码：JSON → UTF8 → Base64。Base64 只含字母数字与 +/=，
    /// 不含引号/逗号/方括号，避免嵌套转义在 flow list / block list 里被拆坏
    /// （中文路径常含顿号、书名含引号，真机已踩过 sources 被拆坏的坑）。
    public var frontmatterValue: String {
        let obj: [String: String] = ["id": chunkID, "source": source, "heading": heading]
        guard let data = try? JSONSerialization.data(withJSONObject: obj,
                                                      options: [.sortedKeys]) else { return "" }
        return data.base64EncodedString()
    }

    public init?(frontmatterValue: String) {
        guard let data = Data(base64Encoded: frontmatterValue),
              let obj = (try? JSONSerialization.jsonObject(with: data)) as? [String: String],
              let id = obj["id"], !id.isEmpty else { return nil }
        self.chunkID = id
        self.source = obj["source"] ?? ""
        self.heading = obj["heading"] ?? ""
    }
}

// MARK: - markdown 解析与清洗

/// wiki markdown 的解析 / 清洗。清洗只做「对搜索无意义」的剥离：
/// 格式符号（标题井号、强调、行内代码反引号、引用符、表格分隔线、HTML 标签、
/// markdown 链接语法壳）不参与检索，但正文文字、代码内容、链接文字全部保留。
///
/// 词条规范参考 tools/knowledge-wiki（Claude Managed Agents memory store）：
/// - 文件头 YAML frontmatter：name（slug，与文件名一致）/ title / description / tags；
/// - 正文用 [[slug]] 双链关联其它词条；
/// - 冲突保留并显式标记 CONFLICT:，不擅自裁决。
public enum WikiPageParser {

    /// 双链语法：[[目标]] 或 [[目标|别名]]。目标与别名都算实体关键词。
    static let wikilinkPattern = try! NSRegularExpression(
        pattern: #"\[\[([^\[\]\n]+?)\]\]"#)

    /// 解析一个 wiki markdown 文件。frontmatter 缺失时标题回退文件名。
    public static func parse(markdown: String, filePath: String) -> WikiPageRecord {
        let (frontmatter, body) = splitFrontmatter(markdown)
        let fileName = (filePath as NSString).lastPathComponent
        let stem = fileName.hasSuffix(".md") ? String(fileName.dropLast(3)) : fileName

        // 标题优先级：title > name（slug） > 文件名。
        // title 与 name 分开收集，最后按优先级合并——不依赖 frontmatter 行顺序。
        var explicitTitle: String?
        var nameSlug: String?
        var pageDescription = ""
        var tags: [String] = []
        for line in frontmatter {
            guard let (key, value) = parseFrontmatterField(line) else { continue }
            switch key {
            case "title":
                if explicitTitle == nil, !value.isEmpty { explicitTitle = value }
            case "name":
                if nameSlug == nil, !value.isEmpty { nameSlug = value }
            case "description":
                pageDescription = value
            case "tags", "alias", "aliases", "关键词", "别名":
                tags.append(contentsOf: splitList(value))
            default:
                break
            }
        }
        // 块列表写法（`tags:` 下缩进 `- item`）。
        tags.append(contentsOf: blockListItems(frontmatter: frontmatter, key: "tags"))
        tags.append(contentsOf: blockListItems(frontmatter: frontmatter, key: "aliases"))

        let links = extractWikilinks(body)
        let cleaned = cleanBody(body)
        var dedupedTags: [String] = []
        var seenTags = Set<String>()
        for tag in tags where seenTags.insert(tag).inserted { dedupedTags.append(tag) }
        let sourceChunks = Self.parseSourceChunks(frontmatter)
        return WikiPageRecord(filePath: filePath,
                              title: explicitTitle ?? nameSlug ?? stem,
                              tags: dedupedTags, links: links, body: cleaned,
                              description: pageDescription,
                              sourceChunks: sourceChunks)
    }

    /// 解析 frontmatter 的 `source_chunks`（每行一个 JSON 对象，或 flow list）。
    public static func parseSourceChunks(_ frontmatter: [String]) -> [WikiChunkRef] {
        var refs: [WikiChunkRef] = []
        var seen = Set<String>()
        var collecting = false
        for line in frontmatter {
            if let (key, value) = parseFrontmatterField(line) {
                collecting = (key == "source_chunks")
                if collecting, !value.isEmpty {
                    // flow list: ["{...}", "{...}"]；逐项解 JSON。
                    for raw in splitListQuoted(value) {
                        guard let ref = WikiChunkRef(frontmatterValue: raw),
                              seen.insert(ref.chunkID).inserted else { continue }
                        refs.append(ref)
                    }
                }
                continue
            }
            let trimmed = line.trimmingCharacters(in: .whitespaces)
            if collecting, trimmed.hasPrefix("-") {
                let raw = String(trimmed.dropFirst()).trimmingCharacters(in: .whitespaces)
                    .trimmingCharacters(in: CharacterSet(charactersIn: "\"'"))
                guard let ref = WikiChunkRef(frontmatterValue: raw),
                      seen.insert(ref.chunkID).inserted else { continue }
                refs.append(ref)
            }
        }
        return refs
    }

    // MARK: Frontmatter

    /// 拆出 YAML frontmatter（首行必须是 `---`）与正文。
    static func splitFrontmatter(_ markdown: String) -> (frontmatter: [String], body: String) {
        var lines = markdown.components(separatedBy: "\n")
        guard lines.first?.trimmingCharacters(in: .whitespaces) == "---" else {
            return ([], markdown)
        }
        lines.removeFirst()
        var meta: [String] = []
        while !lines.isEmpty {
            let line = lines.removeFirst()
            if line.trimmingCharacters(in: .whitespaces) == "---"
                || line.trimmingCharacters(in: .whitespaces) == "..." {
                return (meta, lines.joined(separator: "\n"))
            }
            meta.append(line)
        }
        // 未闭合的 frontmatter：整体视为无 frontmatter，防止正文被吞。
        return ([], markdown)
    }

    /// `key: value` 行解析；缩进续行 / 列表项返回 nil（由块列表逻辑处理）。
    static func parseFrontmatterField(_ line: String) -> (key: String, value: String)? {
        guard !line.hasPrefix(" "), !line.hasPrefix("-"), !line.hasPrefix("#") else {
            return nil
        }
        guard let colon = line.firstIndex(of: ":") else { return nil }
        let key = String(line[line.startIndex..<colon])
            .trimmingCharacters(in: .whitespaces).lowercased()
        guard !key.isEmpty, key.allSatisfy({ $0.isLetter || $0.isNumber || $0 == "_" }) else {
            return nil
        }
        let value = String(line[line.index(after: colon)...])
            .trimmingCharacters(in: .whitespaces)
            .trimmingCharacters(in: CharacterSet(charactersIn: "\"'"))
        return (key, value)
    }

    /// 标量值拆列表：`[a, b]` / `a, b` / `"a" "b"`。
    static func splitList(_ value: String) -> [String] {
        var trimmed = value.trimmingCharacters(in: .whitespaces)
        if trimmed.hasPrefix("["), trimmed.hasSuffix("]") {
            trimmed = String(trimmed.dropFirst().dropLast())
        }
        var items: [String] = []
        for piece in trimmed.split(whereSeparator: { ",、;；".contains($0) }) {
            let item = piece.trimmingCharacters(in: .whitespaces)
                .trimmingCharacters(in: CharacterSet(charactersIn: "\"'"))
            if !item.isEmpty { items.append(item) }
        }
        return items
    }

    /// 从 frontmatter 行流中提取「块列表」项（`tags:` 下缩进的 `- item`）。
    static func blockListItems(frontmatter: [String], key: String) -> [String] {
        var collecting = false
        var items: [String] = []
        for line in frontmatter {
            if let (k, v) = parseFrontmatterField(line) {
                collecting = (k == key)
                if collecting { items.append(contentsOf: splitListQuoted(v)) }
                continue
            }
            let trimmed = line.trimmingCharacters(in: .whitespaces)
            if collecting, trimmed.hasPrefix("-") {
                let item = String(trimmed.dropFirst())
                    .trimmingCharacters(in: .whitespaces)
                    .trimmingCharacters(in: CharacterSet(charactersIn: "\"'"))
                if !item.isEmpty { items.append(item) }
            }
        }
        return items
    }

    /// 引号感知的 flow list 切分：`["…身份、种族.pdf", "b.pdf"]` → 两项。
    /// 文档路径常含中文顿号/逗号，不加引号感知会把一个路径拆成多段；
    /// 无引号的旧格式与 splitList 行为一致。
    static func splitListQuoted(_ value: String) -> [String] {
        var trimmed = value.trimmingCharacters(in: .whitespaces)
        guard trimmed.hasPrefix("[") else { return splitList(trimmed) }
        trimmed = String(trimmed.dropFirst())
        if trimmed.hasSuffix("]") { trimmed = String(trimmed.dropLast()) }
        var items: [String] = []
        var current = ""
        var inQuotes = false
        var escaped = false
        for ch in trimmed {
            if inQuotes {
                if escaped {
                    current.append(ch)
                    escaped = false
                } else if ch == "\\" {
                    escaped = true
                } else if ch == "\"" {
                    inQuotes = false
                    items.append(current)
                    current = ""
                } else {
                    current.append(ch)
                }
            } else if ch == "\"" {
                inQuotes = true
            } else if ",、;；".contains(ch) {
                let piece = current.trimmingCharacters(in: .whitespaces)
                if !piece.isEmpty { items.append(piece) }
                current = ""
            } else {
                current.append(ch)
            }
        }
        if !inQuotes {
            let tail = current.trimmingCharacters(in: .whitespaces)
            if !tail.isEmpty { items.append(tail) }
        }
        return items
            .map { $0.trimmingCharacters(in: .whitespaces) }
            .filter { !$0.isEmpty }
    }

    // MARK: 双链

    /// 提取正文里的全部 [[目标]]（[[目标|别名]] 目标与别名都算实体关键词）。
    public static func extractWikilinks(_ body: String) -> [String] {
        let ns = body as NSString
        let matches = wikilinkPattern.matches(in: body,
                                              range: NSRange(location: 0, length: ns.length))
        var links: [String] = []
        var seen = Set<String>()
        for match in matches {
            guard match.numberOfRanges > 1 else { continue }
            let raw = ns.substring(with: match.range(at: 1))
            let parts = raw.split(separator: "|", maxSplits: 1,
                                  omittingEmptySubsequences: true)
                .map { $0.trimmingCharacters(in: .whitespaces) }
            for part in parts where !part.isEmpty {
                let normalized = part.replacingOccurrences(of: " ", with: "")
                if seen.insert(normalized).inserted { links.append(part) }
            }
        }
        return links
    }

    // MARK: 清洗

    /// 剥离对 FTS 检索无意义的 markdown 基础格式符号，保留全部可读文本。
    public static func cleanBody(_ body: String) -> String {
        var text = body
        // 围栏代码块：保留内容，去掉 ``` 语言标注行。
        text = text.replacingOccurrences(
            of: #"```[a-zA-Z0-9_+-]*\n"#, with: "", options: .regularExpression)
        text = text.replacingOccurrences(of: "```", with: "")
        // HTML 标签去壳（保留标签间文本）。
        text = text.replacingOccurrences(
            of: #"</?[a-zA-Z][a-zA-Z0-9_-]*[^>\n]*>"#, with: "", options: .regularExpression)
        // 图片/链接语法：![alt](url) → alt；[text](url) → text。
        text = text.replacingOccurrences(
            of: #"!\[([^\]]*)\]\([^)]*\)"#, with: "$1", options: .regularExpression)
        text = text.replacingOccurrences(
            of: #"\[([^\]]*)\]\([^)]*\)"#, with: "$1", options: .regularExpression)
        // 双链取原始文字：[[目标|别名]] → 目标|别名（竖线稍后统一换空格）。
        text = text.replacingOccurrences(
            of: #"\[\[([^\[\]\n]+?)\]\]"#, with: " $1 ", options: .regularExpression)
        text = text.replacingOccurrences(of: "|", with: " ")
        // 行首标记：标题井号、引用、列表符、表格分隔行。
        text = text.replacingOccurrences(
            of: #"(?m)^\s{0,3}#{1,6}\s*"#, with: "", options: .regularExpression)
        text = text.replacingOccurrences(
            of: #"(?m)^\s{0,3}>\s?"#, with: "", options: .regularExpression)
        text = text.replacingOccurrences(
            of: #"(?m)^\s{0,3}[-*+]\s+"#, with: "", options: .regularExpression)
        text = text.replacingOccurrences(
            of: #"(?m)^\s{0,3}\d+[.)]\s+"#, with: "", options: .regularExpression)
        text = text.replacingOccurrences(
            of: #"(?m)^\s{0,3}\|?[\s:|-]+\|[\s:|-]*$"#, with: "", options: .regularExpression)
        // 行内强调 / 高亮 / 删除线 / 行内代码壳。
        text = text.replacingOccurrences(
            of: #"\*{1,3}([^*]+)\*{1,3}"#, with: "$1", options: .regularExpression)
        text = text.replacingOccurrences(
            of: #"_{1,3}([^_]+)_{1,3}"#, with: "$1", options: .regularExpression)
        text = text.replacingOccurrences(
            of: #"==([^=]+)=="#, with: "$1", options: .regularExpression)
        text = text.replacingOccurrences(of: "~~", with: "")
        text = text.replacingOccurrences(of: "`", with: "")
        // CONFLICT: / MOVED TO 等协议标记的文字本身保留（含语义）。
        return text
            .components(separatedBy: "\n")
            .map { $0.trimmingCharacters(in: .whitespaces) }
            .joined(separator: "\n")
            .replacingOccurrences(of: "\n\n\n", with: "\n\n")
    }
}
