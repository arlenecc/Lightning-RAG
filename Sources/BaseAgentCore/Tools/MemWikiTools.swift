import Foundation

// MARK: - 参数辅助

private extension Dictionary where Key == String, Value == JSONValue {
    func trimmed(_ key: String) -> String {
        (self[key]?.stringValue ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
    }
    func bounded(_ key: String, default value: Int, range: ClosedRange<Int>) -> Int {
        Swift.min(Swift.max(self[key]?.intValue ?? value, range.lowerBound), range.upperBound)
    }
}

/// `long_memory(op="search")`：使用 jieba MixSegment + FTS5 bm25(10,5,3,1)
/// 检索 `<workspace>/memwiki`，命中后回读 markdown 原文返回给模型参考。
public final class MemWikiSearchTool: AgentTool {
    public let name = "memwiki_search"
    public let description = "检索记忆 wiki（FTS5 BM25 加权），命中后返回对应 markdown 原文。"
    public let parameters: JSONValue = .object([
        "type": .string("object"),
        "properties": .object([
            "query": .object(["type": .string("string"),
                              "description": .string("用用户原始措辞检索记忆")]),
            "top_k": .object(["type": .string("integer"),
                              "description": .string("返回条数，默认 5，范围 1-20")]),
        ]),
        "required": .array([.string("query")]),
    ])

    private let store: MemWikiStore?

    public init(store: MemWikiStore?) {
        self.store = store
    }

    public func run(_ args: [String: JSONValue]) async throws -> ToolResult {
        guard let store else { return .fail("记忆 wiki 索引未就绪") }
        let query = args.trimmed("query")
        guard !query.isEmpty else { return .fail("缺少参数: query") }
        let topK = args.bounded("top_k", default: 5, range: 1...20)
        do {
            try store.sync()
            let hits = try store.search(query: query, limit: topK, includeArchived: true)
            guard !hits.isEmpty else { return .ok("未检索到相关记忆。") }
            store.recordUse(filePaths: hits.map(\.filePath))
            // 命中后读取对应 wiki 的 markdown 原文返回，供模型参考总结回复。
            let sections = hits.compactMap { hit -> String? in
                guard let markdown = store.readOriginal(filePath: hit.filePath) else { return nil }
                return "### \(hit.title) (\(hit.meta.type.rawValue))\n\(markdown)"
            }
            guard !sections.isEmpty else { return .ok("记忆索引过期：原文文件已不存在。") }
            return .ok(sections.joined(separator: "\n\n---\n\n"))
        } catch {
            return .fail("记忆检索失败：\(error.localizedDescription)")
        }
    }
}

/// `long_memory(op="read")`：按路径（文件名或绝对路径）读取记忆 wiki 原文。
public final class MemWikiReadTool: AgentTool {
    public let name = "memwiki_read"
    public let description = "按文件名或路径读取一条记忆 wiki 的 markdown 原文。"
    public let parameters: JSONValue = .object([
        "type": .string("object"),
        "properties": .object([
            "path": .object(["type": .string("string"),
                             "description": .string("记忆 wiki 文件名或绝对路径")]),
        ]),
        "required": .array([.string("path")]),
    ])

    private let store: MemWikiStore?
    public init(store: MemWikiStore?) { self.store = store }

    public func run(_ args: [String: JSONValue]) async throws -> ToolResult {
        guard let store else { return .fail("记忆 wiki 索引未就绪") }
        let path = args.trimmed("path")
        guard !path.isEmpty else { return .fail("缺少参数: path") }
        let resolved = (path as NSString).isAbsolutePath
            ? path : ((store.directory as NSString).appendingPathComponent(path))
        guard (resolved as NSString).deletingLastPathComponent == store.directory
                || resolved.hasPrefix(store.directory + "/") else {
            return .fail("path 必须位于 memwiki 目录内")
        }
        guard let markdown = store.readOriginal(filePath: resolved) else {
            return .fail("记忆不存在: \(path)")
        }
        store.recordUse(filePaths: [resolved])
        try? store.sync()
        return .ok(markdown)
    }
}

/// `long_memory(op="list")`：列出记忆 wiki 条目（标题/类型/状态/路径）。
public final class MemWikiListTool: AgentTool {
    public let name = "memwiki_list"
    public let description = "列出记忆 wiki 词条（标题、类型、状态、路径）。"
    public let parameters: JSONValue = .object([
        "type": .string("object"),
        "properties": .object([:]),
        "required": .array([]),
    ])

    private let store: MemWikiStore?
    public init(store: MemWikiStore?) { self.store = store }

    public func run(_ args: [String: JSONValue]) async throws -> ToolResult {
        guard let store else { return .fail("记忆 wiki 索引未就绪") }
        try? store.sync()
        let pages = store.allPages()
        guard !pages.isEmpty else { return .ok("暂无记忆词条。") }
        let lines = pages.map { "\($0.1) [\($0.2.type.rawValue)/\($0.2.status.rawValue)] \($0.0)" }
        return .ok(lines.joined(separator: "\n"))
    }
}

/// `long_memory(op="write")`：写入/更新一条记忆 wiki 并增量入库。
public final class MemWikiWriteTool: AgentTool {
    public let name = "memwiki_write"
    public let description = "保存一条值得长期保留的记忆（markdown wiki，含 YAML 元数据与双链）。"
    public let parameters: JSONValue = .object([
        "type": .string("object"),
        "properties": .object([
            "title": .object(["type": .string("string"),
                              "description": .string("记忆标题")]),
            "body": .object(["type": .string("string"),
                             "description": .string("记忆正文，可用 [[实体]] 双链关联其它词条")]),
            "type": .object(["type": .string("string"),
                             "description": .string("记忆类型：profile/preference/correction/constraint/procedure/entity/episode/taskStatus")]),
            "tags": .object(["type": .string("string"),
                             "description": .string("逗号分隔标签/别名")]),
        ]),
        "required": .array([.string("title"), .string("body")]),
    ])

    private let store: MemWikiStore?
    public init(store: MemWikiStore?) { self.store = store }

    public func run(_ args: [String: JSONValue]) async throws -> ToolResult {
        guard let store else { return .fail("记忆 wiki 索引未就绪") }
        let title = args.trimmed("title")
        let body = args.trimmed("body")
        guard !title.isEmpty, !body.isEmpty else { return .fail("title 与 body 必填") }
        let type = MemWikiType(rawValue: args.trimmed("type")) ?? .episode
        let tags = args.trimmed("tags").split(separator: ",")
            .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }.filter { !$0.isEmpty }
        do {
            let path = try store.write(title: title, body: body, tags: tags, type: type)
            return .ok("记忆已保存：\(path)")
        } catch {
            return .fail("记忆保存失败：\(error.localizedDescription)")
        }
    }
}
