import Foundation

// MARK: - 检索命中

/// 一次 wiki 检索的命中：文件路径 + 展示信息 + bm25 分数。
public struct WikiHit: Sendable, Equatable {
    public var filePath: String
    /// 索引里的分词标题（空格连接）；展示标题用 `readOriginal` 回读后覆盖。
    public var title: String
    /// 相关性分数：FTS5 bm25 越小越相关，这里取负归一为「越大越好」。
    public var score: Double

    public init(filePath: String, title: String, score: Double) {
        self.filePath = filePath
        self.title = title
        self.score = score
    }
}

// MARK: - WikiStore

/// 知识 Wiki 的 SQLite FTS5 索引。
///
/// 表结构（列顺序即 bm25 权重顺序，不可调换）：
///
///     CREATE VIRTUAL TABLE wiki USING fts5(
///         title,      -- 权重 10（文件名 / frontmatter title）
///         tags,       -- 权重 5（frontmatter tags / aliases）
///         links,      -- 权重 3（正文双链实体）
///         body,       -- 权重 1（清洗后的正文）
///         file_path UNINDEXED  -- 原文路径，命中后据此回读 markdown
///     )
///
/// 分词与全库 FTS 一致：入库 jieba QuerySegment（CutForSearch，长词展开短词），
/// 查询 jieba MixSegment（Cut，保留最优切分）；jieba 不可用时回退
/// NLTokenizer + CJK bigram（`TextAnalyzer` 内置回退）。
///
/// 排序用 `bm25(wiki, 10.0, 5.0, 3.0, 1.0)`：FTS5 的 bm25 返回「越小越相关」
/// 的值，SQL 里 `ORDER BY rank ASC`，命中后取负归一为「越大越好」。
public final class WikiStore {

    /// 字段权重：title 10 / tags 5 / links 3 / body 1。UNINDEXED 的 file_path
    /// 列排在第 5 位、永远不会被 MATCH 命中，bm25 只传前 4 个权重。
    public static let fieldWeights: [Double] = [10.0, 5.0, 3.0, 1.0]
    /// FTS5 虚表名。
    public static let tableName = "wiki"

    private let db: SQLiteDatabase
    private let lock = NSLock()

    public init(path: String) throws {
        let dir = (path as NSString).deletingLastPathComponent
        if !dir.isEmpty {
            try FileManager.default.createDirectory(atPath: dir,
                                                    withIntermediateDirectories: true)
        }
        db = try SQLiteDatabase(path: path, readOnly: false)
        try createSchema()
    }

    deinit { close() }

    /// 关闭连接（幂等）。
    public func close() {
        db.close()
    }

    /// 词条 → 来源切片的映射表（不进 FTS）。切片溯源不再写进 md frontmatter
    /// （一大串 base64 让词条文件没法看），改存这里：需要时按 file_path 查回，
    /// 双轨检索的气泡与 source 过滤照常工作。
    private static let sourceChunksTable = "wiki_source_chunks"

    private func createSchema() throws {
        // 列顺序 = bm25 权重顺序；file_path 只用于回读原文，不参与全文匹配。
        try db.execute("""
        CREATE VIRTUAL TABLE IF NOT EXISTS \(Self.tableName) USING fts5(
            title,
            tags,
            links,
            body,
            file_path UNINDEXED
        );
        """)
        // 切片溯源映射：refs 为 [WikiChunkRef] 的 JSON。主键 file_path，
        // 与 FTS 行同生命周期（删除/清空/重建一并维护）。
        try db.execute("""
        CREATE TABLE IF NOT EXISTS \(Self.sourceChunksTable)(
            file_path TEXT PRIMARY KEY,
            refs TEXT NOT NULL
        );
        """)
    }

    // MARK: 写入

    /// 覆盖写入一个词条：先按 file_path 删除旧行，再插入新行（分词后入库）。
    public func upsert(_ record: WikiPageRecord) throws {
        lock.lock(); defer { lock.unlock() }
        try insertUnlocked(record)
        try setSourceChunksUnlocked(record.sourceChunks, for: record.filePath)
    }

    /// 事务内全量重建索引（构建完成后调用）：并发检索要么看到完整旧索引、
    /// 要么看到完整新索引，不会出现「clear 后逐页写入中途被查到半空表」的窗口。
    /// 分词在进事务前完成，事务只做 SQL 写入，最小化并发检索被阻塞的时长。
    public func rebuildAll(records: [WikiPageRecord]) throws {
        // jieba 分词较重，放在锁与事务之外。
        let rows: [(title: String, tags: String, links: String,
                    body: String, path: String)] = records.map { record in
            (TextAnalyzer.ftsIndexText(record.title),
             TextAnalyzer.ftsIndexText(record.tags.joined(separator: " ")),
             TextAnalyzer.ftsIndexText(record.links.joined(separator: " ")),
             TextAnalyzer.ftsIndexText(record.body),
             record.filePath)
        }
        // 切片溯源 JSON 同样在事务外编码（Codable，纯 CPU）。
        let chunkRows = records.map { (path: $0.filePath, refsJSON: Self.encodeRefs($0.sourceChunks)) }
        lock.lock(); defer { lock.unlock() }
        try db.transaction {
            try db.execute("DELETE FROM \(Self.tableName)")
            try db.execute("DELETE FROM \(Self.sourceChunksTable)")
            for row in rows {
                try db.execute("""
                INSERT INTO \(Self.tableName)(title, tags, links, body, file_path)
                VALUES(?, ?, ?, ?, ?)
                """, [.text(row.title), .text(row.tags), .text(row.links),
                      .text(row.body), .text(row.path)])
            }
            for row in chunkRows where !row.refsJSON.isEmpty {
                try db.execute("""
                INSERT OR REPLACE INTO \(Self.sourceChunksTable)(file_path, refs)
                VALUES(?, ?)
                """, [.text(row.path), .text(row.refsJSON)])
            }
        }
    }

    /// 调用方须已持有 `lock`。
    private func insertUnlocked(_ record: WikiPageRecord) throws {
        let titleTokens = TextAnalyzer.ftsIndexText(record.title)
        let tagsTokens = TextAnalyzer.ftsIndexText(record.tags.joined(separator: " "))
        let linksTokens = TextAnalyzer.ftsIndexText(record.links.joined(separator: " "))
        let bodyTokens = TextAnalyzer.ftsIndexText(record.body)
        try db.execute("DELETE FROM \(Self.tableName) WHERE file_path = ?",
                       [.text(record.filePath)])
        try db.execute("""
        INSERT INTO \(Self.tableName)(title, tags, links, body, file_path)
        VALUES(?, ?, ?, ?, ?)
        """, [.text(titleTokens), .text(tagsTokens), .text(linksTokens),
              .text(bodyTokens), .text(record.filePath)])
    }

    // MARK: 切片溯源映射（md frontmatter 不再写 source_chunks，改存此表）

    private static func encodeRefs(_ refs: [WikiChunkRef]) -> String {
        guard !refs.isEmpty,
              let data = try? JSONEncoder().encode(refs),
              let json = String(data: data, encoding: .utf8) else { return "" }
        return json
    }

    private static func decodeRefs(_ json: String?) -> [WikiChunkRef] {
        guard let json, let data = json.data(using: .utf8),
              let refs = try? JSONDecoder().decode([WikiChunkRef].self, from: data) else {
            return []
        }
        return refs
    }

    /// 调用方须已持有 lock。空数组删除该行。
    private func setSourceChunksUnlocked(_ refs: [WikiChunkRef], for filePath: String) throws {
        let json = Self.encodeRefs(refs)
        if json.isEmpty {
            try db.execute("DELETE FROM \(Self.sourceChunksTable) WHERE file_path = ?",
                           [.text(filePath)])
        } else {
            try db.execute("""
            INSERT OR REPLACE INTO \(Self.sourceChunksTable)(file_path, refs)
            VALUES(?, ?)
            """, [.text(filePath), .text(json)])
        }
    }

    /// 整表替换来源切片映射（构建/归并阶段结束时的阶段提交）。
    /// 键为 md 文件绝对路径；不出现在 map 里的行会被删除（页被删/归并）。
    /// 与 FTS 索引分开事务：调用方在写完 md 后调用，随后 rebuildAll 重索引。
    public func replaceSourceChunks(_ map: [String: [WikiChunkRef]]) throws {
        let rows = map.compactMap { path, refs -> (String, String)? in
            let json = Self.encodeRefs(refs)
            return json.isEmpty ? nil : (path, json)
        }
        lock.lock(); defer { lock.unlock() }
        try db.transaction {
            try db.execute("DELETE FROM \(Self.sourceChunksTable)")
            for (path, json) in rows {
                try db.execute("""
                INSERT OR REPLACE INTO \(Self.sourceChunksTable)(file_path, refs)
                VALUES(?, ?)
                """, [.text(path), .text(json)])
            }
        }
    }

    /// 读回一个词条的来源切片引用（md 里已不再存，从映射表取）。
    public func sourceChunks(for filePath: String) -> [WikiChunkRef] {
        lock.lock(); defer { lock.unlock() }
        var refs: [WikiChunkRef] = []
        try? db.stream("SELECT refs FROM \(Self.sourceChunksTable) WHERE file_path = ?",
                       [.text(filePath)]) { row in
            refs = Self.decodeRefs(row.text(0))
            return false
        }
        return refs
    }

    /// 批量读回：命中多个词条时一次查齐，避免逐条打开 sqlite 游标。
    public func sourceChunks(forFilePaths paths: [String]) -> [String: [WikiChunkRef]] {
        lock.lock(); defer { lock.unlock() }
        var out: [String: [WikiChunkRef]] = [:]
        guard !paths.isEmpty else { return out }
        let placeholders = Array(repeating: "?", count: paths.count).joined(separator: ",")
        let sql = "SELECT file_path, refs FROM \(Self.sourceChunksTable) WHERE file_path IN (\(placeholders))"
        try? db.stream(sql, paths.map { .text($0) }) { row in
            guard let path = row.text(0) else { return true }
            out[path] = Self.decodeRefs(row.text(1))
            return true
        }
        return out
    }

    /// 删除一个词条的索引行（原文件删除时调用）。
    public func remove(filePath: String) throws {
        lock.lock(); defer { lock.unlock() }
        try db.execute("DELETE FROM \(Self.tableName) WHERE file_path = ?",
                       [.text(filePath)])
        try db.execute("DELETE FROM \(Self.sourceChunksTable) WHERE file_path = ?",
                       [.text(filePath)])
    }

    /// 清空全部索引（重建 wiki 前调用）；页文件由调用方自行处理。
    public func clear() throws {
        lock.lock(); defer { lock.unlock() }
        try db.execute("DELETE FROM \(Self.tableName)")
        try db.execute("DELETE FROM \(Self.sourceChunksTable)")
    }

    // MARK: 查询

    /// BM25 加权检索。query 用 jieba MixSegment 分词（`TextAnalyzer.ftsQuery`
    /// 已封装：引号包词防注入，token 间 OR 连接——任一词命中即进入候选，
    /// 由加权 bm25 决定排序）。`source` 非空时按文件路径子串过滤。
    ///
    /// 返回按相关性降序（bm25 升序）的命中；分数已取负归一为「越大越好」。
    public func search(query: String, limit: Int, source: String? = nil) throws -> [WikiHit] {
        let matchExpression = TextAnalyzer.ftsQuery(query, mode: .or)
        guard !matchExpression.isEmpty else { return [] }
        lock.lock(); defer { lock.unlock() }
        let weights = Self.fieldWeights.map { String($0) }.joined(separator: ", ")
        let capped = max(1, min(limit, 50))
        // file_path LIKE 过滤：source 传文件名子串时定向检索。入库的 title 列
        // 是分词后的 token 序列，中文多词标题的 LIKE 可能失配，不做标题过滤。
        let sql = """
        SELECT file_path, title, bm25(\(Self.tableName), \(weights)) AS rank
        FROM \(Self.tableName)
        WHERE \(Self.tableName) MATCH ?
          AND (? IS NULL OR file_path LIKE '%' || ? || '%')
        ORDER BY rank ASC
        LIMIT \(capped)
        """
        let sourceBinding = (source?.isEmpty ?? true) ? SQLValue.null : .text(source!)
        let bindings: [SQLValue] = [.text(matchExpression), sourceBinding, sourceBinding]
        var hits: [WikiHit] = []
        try db.stream(sql, bindings) { row in
            guard let path = row.text(0) else { return true }
            let rank = row.double(2)
            let rawTitle = row.text(1) ?? ""
            hits.append(WikiHit(filePath: path, title: rawTitle, score: -rank))
            return true
        }
        return hits
    }

    // MARK: 状态

    /// 词条总数。
    public func pageCount() -> Int {
        lock.lock(); defer { lock.unlock() }
        var count = 0
        try? db.stream("SELECT COUNT(*) FROM \(Self.tableName)") { row in
            count = Int(row.int(0))
            return false
        }
        return count
    }

    /// 全部词条（file_path, 分词标题）。
    public func allPages() -> [(filePath: String, title: String)] {
        lock.lock(); defer { lock.unlock() }
        var pages: [(String, String)] = []
        try? db.stream("SELECT file_path, title FROM \(Self.tableName) ORDER BY title") { row in
            guard let path = row.text(0) else { return true }
            pages.append((path, row.text(1) ?? ""))
            return true
        }
        return pages
    }

    // MARK: 原文回读

    /// 命中后回读 markdown 原文，并用 frontmatter 解析出真实标题。
    /// 文件被外部删除时返回 nil（调用方把该命中降级为「索引过期」提示）。
    public static func readOriginal(filePath: String) -> (markdown: String, title: String)? {
        guard let markdown = try? String(contentsOfFile: filePath, encoding: .utf8),
              !markdown.isEmpty else { return nil }
        let record = WikiPageParser.parse(markdown: markdown, filePath: filePath)
        return (markdown, record.title)
    }
}
