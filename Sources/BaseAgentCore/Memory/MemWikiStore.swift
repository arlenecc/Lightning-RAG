import Foundation

// MARK: - 记忆类型与 TTL

/// 记忆类型及其默认有效期（TTL）。按用户对「双时间轴 + 分类 TTL」的要求设定：
/// 任务状态几小时、情节摘要几周、偏好长期但冲突时复核。
public enum MemWikiType: String, Sendable, Equatable, CaseIterable {
    case profile      // 稳定画像/偏好（常驻注入）
    case preference   // 偏好 / 价值观 / 兴趣
    case correction   // 用户纠正 / 明确指令（用什么、不用什么）
    case constraint   // 约束 / 负面记忆（不能做什么、被拒绝过的方案）
    case procedure    // 流程性记忆（可复用成功套路、工具调用配方）
    case entity       // 实体与别名（项目、人物/系统关系）
    case episode      // 情节摘要（任务、做法、结果、教训）
    case taskStatus   // 任务状态（TODO、进度、未闭环问题）

    /// 默认 TTL（天）；0 表示长期有效。
    public var defaultTTLDays: Double {
        switch self {
        case .taskStatus: return 0.5      // 几小时
        case .episode:    return 21       // 几周
        case .procedure:  return 365
        case .entity:     return 1_825
        case .constraint, .correction: return 730
        case .preference, .profile: return 3_650
        }
    }

    /// 画像类记忆常驻上下文，其余按需检索。
    public var isAlwaysInjected: Bool { self == .profile }

    /// 信息稳定度：画像/偏好/纠正/约束/流程/实体为稳定，情节摘要与任务状态易变。
    /// 按类型确定性判定，不依赖抽取模型自觉声明。
    public var isStable: Bool {
        switch self {
        case .taskStatus, .episode: return false
        case .profile, .preference, .correction, .constraint, .procedure, .entity: return true
        }
    }
}

/// 记忆状态：active / archived（归档，可主动搜但不自动注入）/ forgotten（遗忘，检索不再采用）。
public enum MemWikiStatus: String, Sendable, Equatable {
    case active
    case archived
    case forgotten
}

// MARK: - 元数据与命中

public struct MemWikiMeta: Sendable, Equatable {
    public var user: String
    public var scope: String
    public var type: MemWikiType
    /// 何时知道（双时间轴 1）。
    public var knownAt: Date
    /// 何时生效（双时间轴 2）。
    public var effectiveAt: Date
    public var expiresAt: Date
    public var ttlDays: Double
    public var importance: Double
    public var useCount: Int
    public var lastUsedAt: Date
    public var status: MemWikiStatus
    public var statusReason: String

    public init(user: String = "", scope: String = "global", type: MemWikiType = .episode,
                knownAt: Date = Date(), effectiveAt: Date? = nil,
                ttlDays: Double? = nil, importance: Double = 0.5,
                useCount: Int = 0, lastUsedAt: Date? = nil,
                status: MemWikiStatus = .active, statusReason: String = "") {
        self.user = user
        self.scope = scope
        self.type = type
        self.knownAt = knownAt
        self.effectiveAt = effectiveAt ?? knownAt
        self.ttlDays = ttlDays ?? type.defaultTTLDays
        self.expiresAt = self.effectiveAt.addingTimeInterval(self.ttlDays * 86_400)
        self.importance = min(1, max(0, importance))
        self.useCount = useCount
        self.lastUsedAt = lastUsedAt ?? knownAt
        self.status = status
        self.statusReason = statusReason
    }
}

public struct MemWikiHit: Sendable, Equatable {
    /// markdown 原文绝对路径（命中后据此回读原文）。
    public var filePath: String
    public var title: String
    /// BM25 归一化相关性（越大越好）。
    public var relevance: Double
    /// 融合分：相关性 + 新近度 + 重要性 + 历史使用率。
    public var score: Double
    public var meta: MemWikiMeta

    public init(filePath: String, title: String, relevance: Double,
                score: Double, meta: MemWikiMeta) {
        self.filePath = filePath
        self.title = title
        self.relevance = relevance
        self.score = score
        self.meta = meta
    }
}

// MARK: - MemWikiStore

/// 记忆 Wiki 的 SQLite FTS5 索引（参考 `WikiStore` 实现，独立表 `memory`）。
///
///     CREATE VIRTUAL TABLE memory USING fts5(
///         title, tags, links, body, file_path UNINDEXED
///     )
///
/// 清洗 / YAML frontmatter / 双链解析复用 `WikiPageParser`；入库用 jieba
/// QuerySegment（`TextAnalyzer.ftsIndexText`），查询用 jieba MixSegment
/// （`TextAnalyzer.ftsQuery`）；BM25 权重数组按列顺序 `[10, 5, 3, 1]`。
/// 命中后按 `file_path` 回读 markdown 原文交给模型参考。
public final class MemWikiStore: @unchecked Sendable {
    /// 列顺序即 bm25 权重顺序：title 10 / tags 5 / links 3 / body 1。
    public static let fieldWeights: [Double] = [10.0, 5.0, 3.0, 1.0]
    public static let tableName = "memory"
    public static let directoryName = "memwiki"
    /// 自动注入纯相关性阈值（BM25 归一化值低于此值不注入，避免 OR 查询引入弱相关记忆）。
    public static let defaultMinRelevance: Double = 1.5
    /// 自动注入融合分阈值（相关性 + 新近度 + 重要性 + 使用率）。
    public static let defaultAutoInjectThreshold: Double = 0.28
    /// 自动注入条数上限。
    public static let defaultAutoInjectLimit = 5
    /// active 记忆长期未被使用、降级 archive 的天数。
    public static let archiveAfterUnusedDays: Double = 60
    /// 反复使用触发提权的次数。
    public static let promoteUseCount = 3

    public let directory: String
    public let dbPath: String
    private let db: SQLiteDatabase
    private let lock = NSRecursiveLock()
    /// 已同步文件的「内容指纹」→ 避免重复分词/写库。
    private var syncedHashes: [String: String] = [:]

    public init(directory: String) throws {
        self.directory = directory
        self.dbPath = (directory as NSString).appendingPathComponent("index.sqlite")
        try FileManager.default.createDirectory(atPath: directory,
                                                withIntermediateDirectories: true)
        self.db = try SQLiteDatabase(path: dbPath, readOnly: false)
        try createSchema()
        loadSyncedHashes()
    }

    public convenience init(workspace: String) throws {
        try self.init(directory: (workspace as NSString)
            .appendingPathComponent(Self.directoryName))
    }

    deinit { close() }

    public func close() { db.close() }

    private func createSchema() throws {
        try db.execute("""
        CREATE VIRTUAL TABLE IF NOT EXISTS \(Self.tableName) USING fts5(
            title, tags, links, body, file_path UNINDEXED
        );
        """)
        try db.execute("""
        CREATE TABLE IF NOT EXISTS memory_meta (
            file_path TEXT PRIMARY KEY,
            title_key TEXT NOT NULL DEFAULT '',
            user TEXT NOT NULL DEFAULT '',
            scope TEXT NOT NULL DEFAULT 'global',
            type TEXT NOT NULL DEFAULT 'episode',
            known_at REAL NOT NULL,
            effective_at REAL NOT NULL,
            expires_at REAL NOT NULL,
            ttl_days REAL NOT NULL,
            importance REAL NOT NULL DEFAULT 0.5,
            use_count INTEGER NOT NULL DEFAULT 0,
            last_used_at REAL NOT NULL,
            status TEXT NOT NULL DEFAULT 'active',
            status_reason TEXT NOT NULL DEFAULT ''
        );
        """)
        try db.execute("""
        CREATE TABLE IF NOT EXISTS memory_sync (
            file_path TEXT PRIMARY KEY,
            content_hash TEXT NOT NULL,
            stat_sig TEXT NOT NULL DEFAULT ''
        );
        """)
        try db.execute("""
        CREATE INDEX IF NOT EXISTS idx_memory_meta_filter
        ON memory_meta(status, type, last_used_at)
        """)
        // 兼容旧库：缺列时先补列，再建索引（顺序不能反），并清掉 stat_sig 触发回填。
        try? db.execute("ALTER TABLE memory_sync ADD COLUMN stat_sig TEXT NOT NULL DEFAULT ''")
        var hasTitleKeyColumn = false
        try? db.stream("PRAGMA table_info(memory_meta)") { row in
            if row.text(1) == "title_key" { hasTitleKeyColumn = true }
            return true
        }
        if !hasTitleKeyColumn {
            try db.execute("ALTER TABLE memory_meta ADD COLUMN title_key TEXT NOT NULL DEFAULT ''")
            try db.execute("UPDATE memory_sync SET stat_sig = ''")
        }
        try db.execute("""
        CREATE INDEX IF NOT EXISTS idx_memory_meta_title_key
        ON memory_meta(title_key)
        """)
    }

    private func loadSyncedHashes() {
        lock.lock(); defer { lock.unlock() }
        try? db.stream("SELECT file_path, COALESCE(stat_sig, content_hash) FROM memory_sync") { row in
            guard let path = row.text(0) else { return true }
            syncedHashes[path] = row.text(1) ?? ""
            return true
        }
    }

    // MARK: 扫描与增量入库

    /// 扫描 `<directory>/**/*.md`，按内容指纹增量清洗、分词并入库；
    /// 已消失的文件从索引与元数据中清理。返回本次新增/更新的词条数。
    @discardableResult
    public func sync() throws -> Int {
        let fm = FileManager.default
        let enumerator = fm.enumerator(atPath: directory)
        var files: [String] = []
        while let item = enumerator?.nextObject() as? String {
            // `_index.md` 等 `_` 开头的元信息文件只供外部软件查看/编辑导航，
            // 不是记忆词条，绝不入库污染检索（同 WikiBuilder 的排除规则）。
            guard item.hasSuffix(".md"), !item.hasPrefix("."), !item.hasPrefix("_") else {
                continue
            }
            files.append((directory as NSString).appendingPathComponent(item))
        }
        var current: [String: String] = [:]
        var changed: [(path: String, hash: String, markdown: String)] = []
        for path in files {
            // 先 stat（size + mtime）快速判定：未变的词条直接跳过读盘与分词。
            // 每次用户请求都会调 sync()，避免全量读几千个 md 文件造成延迟。
            let attrs = try? fm.attributesOfItem(atPath: path)
            let size = (attrs?[.size] as? NSNumber)?.intValue ?? 0
            let mtime = (attrs?[.modificationDate] as? Date)?.timeIntervalSince1970 ?? 0
            let statSig = "\(size)_\(Int64(mtime * 1_000))"
            let previous = lock.withLock { syncedHashes[path] }
            if previous == statSig { current[path] = statSig; continue }
            guard let data = fm.contents(atPath: path),
                  let markdown = String(data: data, encoding: .utf8),
                  !markdown.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
                continue
            }
            current[path] = statSig
            changed.append((path, statSig, markdown))
        }
        let removed = lock.withLock { Set(syncedHashes.keys).subtracting(current.keys) }

        // 分词较重，放在锁与事务之外。
        let rows = changed.map { item -> (String, String, String, String, String, String, MemWikiMeta) in
            let record = WikiPageParser.parse(markdown: item.markdown, filePath: item.path)
            let meta = Self.parseMeta(markdown: item.markdown, type: .episode)
            return (
                TextAnalyzer.ftsIndexText(record.title),
                TextAnalyzer.ftsIndexText(record.tags.joined(separator: " ")),
                TextAnalyzer.ftsIndexText(record.links.joined(separator: " ")),
                TextAnalyzer.ftsIndexText(record.body),
                item.path,
                MemWikiLifecycle.normalizedTitleKey(record.title),
                meta
            )
        }

        lock.lock(); defer { lock.unlock() }
        try db.transaction {
            for path in removed {
                try db.execute("DELETE FROM \(Self.tableName) WHERE file_path = ?", [.text(path)])
                try db.execute("DELETE FROM memory_meta WHERE file_path = ?", [.text(path)])
                try db.execute("DELETE FROM memory_sync WHERE file_path = ?", [.text(path)])
                syncedHashes.removeValue(forKey: path)
            }
            for row in rows {
                try db.execute("DELETE FROM \(Self.tableName) WHERE file_path = ?",
                               [.text(row.4)])
                try db.execute("""
                INSERT INTO \(Self.tableName)(title, tags, links, body, file_path)
                VALUES(?, ?, ?, ?, ?)
                """, [.text(row.0), .text(row.1), .text(row.2), .text(row.3), .text(row.4)])
                try Self.writeMeta(row.6, titleKey: row.5, for: row.4, db: db)
                let sig = changed.first { $0.path == row.4 }?.hash ?? ""
                try db.execute("""
                INSERT OR REPLACE INTO memory_sync(file_path, content_hash, stat_sig)
                VALUES(?, ?, ?)
                """, [.text(row.4), .text(sig), .text(sig)])
                syncedHashes[row.4] = sig
            }
        }
        // `_index.md` 只在词条确有增删或索引文件缺失时重建：
        // dynamicContextPrompt 每轮都会调 sync()，无变化时不重复读全库与写盘。
        let indexPath = (directory as NSString).appendingPathComponent("_index.md")
        if !removed.isEmpty || !rows.isEmpty
            || !FileManager.default.fileExists(atPath: indexPath) {
            rebuildIndexLocked()
        }
        return rows.count
    }

    // MARK: 检索

    /// 按 jieba MixSegment 分词 + FTS5 `bm25(memory, 10,5,3,1)` 检索，
    /// 并融合相关性、新近度、重要性、历史使用率排序。
    /// - `includeArchived`：主动搜索可包含归档记忆；自动注入应为 false。
    /// - `user`/`scope`/`types`：结构化过滤。
    public func search(query: String,
                       limit: Int = 10,
                       includeArchived: Bool = true,
                       user: String? = nil,
                       scope: String? = nil,
                       types: Set<MemWikiType>? = nil,
                       now: Date = Date()) throws -> [MemWikiHit] {
        let match = TextAnalyzer.ftsQuery(query, mode: .or)
        guard !match.isEmpty else { return [] }
        let weights = Self.fieldWeights.map { String($0) }.joined(separator: ", ")
        let capped = max(1, min(limit, 50))
        let statusClause = includeArchived
            ? "meta.status != 'forgotten'"
            : "meta.status = 'active'"
        let userClause = (user?.isEmpty ?? true) ? "1=1" : "(meta.user = '' OR meta.user = ?)"
        let scopeClause = (scope?.isEmpty ?? true) ? "1=1"
            : "(meta.scope = 'global' OR meta.scope = ?)"
        var bindings: [SQLValue] = [.text(match)]
        if !(user?.isEmpty ?? true) { bindings.append(.text(user!)) }
        if !(scope?.isEmpty ?? true) { bindings.append(.text(scope!)) }
        let typeClause: String
        if let types, !types.isEmpty {
            typeClause = "meta.type IN (" + Array(repeating: "?", count: types.count)
                .joined(separator: ",") + ")"
            bindings.append(contentsOf: types.map { .text($0.rawValue) })
        } else {
            typeClause = "1=1"
        }
        bindings.append(.int(Int64(capped * 4)))

        let sql = """
        SELECT memory.file_path, memory.title,
               bm25(\(Self.tableName), \(weights)) AS rank,
               meta.user, meta.scope, meta.type, meta.known_at, meta.effective_at,
               meta.expires_at, meta.ttl_days, meta.importance, meta.use_count,
               meta.last_used_at, meta.status, meta.status_reason
        FROM \(Self.tableName)
        JOIN memory_meta meta ON meta.file_path = memory.file_path
        WHERE \(Self.tableName) MATCH ?
          AND \(statusClause) AND \(userClause) AND \(scopeClause) AND \(typeClause)
        ORDER BY rank ASC
        LIMIT ?
        """
        var hits: [MemWikiHit] = []
        try lock.withLock {
            try db.stream(sql, bindings) { row in
                guard let path = row.text(0) else { return true }
                let relevance = max(0, -row.double(2))
                let meta = Self.readMeta(row)
                let score = Self.fusedScore(relevance: relevance, meta: meta, now: now)
                hits.append(MemWikiHit(filePath: path, title: row.text(1) ?? "",
                                       relevance: relevance, score: score, meta: meta))
                return true
            }
        }
        return Array(hits.sorted { $0.score > $1.score }.prefix(capped))
    }

    /// 融合相关性、新近度、重要性、历史使用率（0~1）。
    public static func fusedScore(relevance: Double, meta: MemWikiMeta,
                                  now: Date = Date()) -> Double {
        let rel = min(1, relevance / 8.0)
        let ageDays = max(0, now.timeIntervalSince(meta.effectiveAt) / 86_400)
        let recency = exp(-ageDays / 45.0)
        let usage = min(1, Double(meta.useCount) / 10.0)
        let raw = 0.55 * rel + 0.15 * recency + 0.20 * meta.importance + 0.10 * usage
        let archivePenalty: Double = meta.status == .archived ? 0.75 : 1.0
        return raw * archivePenalty
    }

    // MARK: 原文回读与写入

    /// 命中后回读 markdown 原文（供模型参考总结回复）。
    public func readOriginal(filePath: String) -> String? {
        guard let data = FileManager.default.contents(atPath: filePath),
              let text = String(data: data, encoding: .utf8),
              !text.isEmpty else { return nil }
        return text
    }

    /// 写入一条记忆 wiki（带 YAML frontmatter），随后增量同步入库。
    @discardableResult
    public func write(title: String, body: String, tags: [String] = [],
                      type: MemWikiType = .episode, meta: MemWikiMeta? = nil,
                      syncAfter: Bool = true) throws -> String {
        let slug = Self.slugify(title)
        let filePath = (directory as NSString).appendingPathComponent("\(slug).md")
        let m = meta ?? MemWikiMeta(type: type)
        let markdown = Self.renderMarkdown(title: title, tags: tags, meta: m, body: body)
        try markdown.write(toFile: filePath, atomically: true, encoding: .utf8)
        if syncAfter { try sync() }
        return filePath
    }

    public static func renderMarkdown(title: String, tags: [String],
                                      meta: MemWikiMeta, body: String) -> String {
        let fm = DateFormatter()
        fm.dateFormat = "yyyy-MM-dd HH:mm"
        let tagLine = tags.isEmpty ? "[]" : "[" + tags.joined(separator: ", ") + "]"
        return """
        ---
        title: \(title)
        tags: \(tagLine)
        type: \(meta.type.rawValue)
        stability: \(meta.type.isStable ? "stable" : "volatile")
        user: \(meta.user)
        scope: \(meta.scope)
        known_at: \(fm.string(from: meta.knownAt))
        effective_at: \(fm.string(from: meta.effectiveAt))
        ttl_days: \(meta.ttlDays)
        importance: \(String(format: "%.2f", meta.importance))
        ---

        \(body)
        """
    }

    // MARK: 生命周期：提权 / 归档 / 遗忘

    /// 检索命中后记账：提高使用次数与重要性（被反复用到的记忆优先采用）。
    public func recordUse(filePaths: [String]) {
        guard !filePaths.isEmpty else { return }
        let now = Date().timeIntervalSince1970
        lock.lock(); defer { lock.unlock() }
        try? db.transaction {
            for path in Set(filePaths) {
                try db.execute("""
                UPDATE memory_meta SET use_count = use_count + 1,
                    last_used_at = ?,
                    importance = MIN(1.0, importance + 0.05)
                WHERE file_path = ?
                """, [.double(now), .text(path)])
            }
        }
    }

    /// 定期维护：过期 → forgotten（检索不再采用）；有效期内长期未使用 → archived
    /// （可主动搜索、不自动注入）；反复使用由 `recordUse` 提权。
    /// 返回 (遗忘数, 归档数)。
    public func maintain(now: Date = Date()) -> (forgotten: Int, archived: Int) {
        let nowTs = now.timeIntervalSince1970
        let archiveCutoff = now.addingTimeInterval(-Self.archiveAfterUnusedDays * 86_400)
            .timeIntervalSince1970
        lock.lock(); defer { lock.unlock() }
        var forgotten = 0
        var archived = 0
        var expiredPaths: [String] = []
        var idlePaths: [String] = []
        try? db.stream("SELECT file_path FROM memory_meta WHERE status != 'forgotten' AND expires_at < ?",
                       [.double(nowTs)]) { row in
            if let p = row.text(0) { expiredPaths.append(p) }
            return true
        }
        try? db.stream("""
            SELECT file_path FROM memory_meta
            WHERE status = 'active' AND expires_at >= ? AND last_used_at < ?
            """, [.double(nowTs), .double(archiveCutoff)]) { row in
            if let p = row.text(0) { idlePaths.append(p) }
            return true
        }
        try? db.transaction {
            for path in expiredPaths {
                try db.execute("""
                UPDATE memory_meta SET status = 'forgotten', status_reason = 'expired'
                WHERE file_path = ?
                """, [.text(path)])
            }
            for path in idlePaths {
                try db.execute("""
                UPDATE memory_meta SET status = 'archived', status_reason = 'unused'
                WHERE file_path = ?
                """, [.text(path)])
            }
        }
        forgotten = expiredPaths.count
        archived = idlePaths.count
        if forgotten > 0 || archived > 0 { rebuildIndexLocked() }
        return (forgotten, archived)
    }

    public func pageCount() -> Int {
        lock.lock(); defer { lock.unlock() }
        var n = 0
        try? db.stream("SELECT COUNT(*) FROM \(Self.tableName)") { row in
            n = Int(row.int(0)); return false
        }
        return n
    }

    /// 标题归一化键对应的词条路径（跨 slug 精确判重，避免同一事实散成多个词条）。
    /// 排除 `_index.md` 等元信息文件，且可指定忽略自身路径。
    public func path(forTitleKey key: String, excluding filePath: String? = nil) -> String? {
        guard !key.isEmpty else { return nil }
        lock.lock(); defer { lock.unlock() }
        var found: String?
        let sql = filePath == nil
            ? "SELECT file_path FROM memory_meta WHERE title_key = ? LIMIT 1"
            : "SELECT file_path FROM memory_meta WHERE title_key = ? AND file_path != ? LIMIT 1"
        let bindings: [SQLValue] = filePath == nil ? [.text(key)] : [.text(key), .text(filePath!)]
        try? db.stream(sql, bindings) { row in found = row.text(0); return false }
        return found
    }

    public func hasTitleKey(_ key: String, excluding filePath: String? = nil) -> Bool {
        path(forTitleKey: key, excluding: filePath) != nil
    }

    public func allPages(status: MemWikiStatus? = nil,
                         type: MemWikiType? = nil) -> [(filePath: String, title: String,
                                                        meta: MemWikiMeta)] {
        lock.lock(); defer { lock.unlock() }
        var out: [(String, String, MemWikiMeta)] = []
        var clauses: [String] = []
        if let status { clauses.append("meta.status = '\(status.rawValue)'") }
        if let type { clauses.append("meta.type = '\(type.rawValue)'") }
        let whereClause = clauses.isEmpty ? "" : "WHERE " + clauses.joined(separator: " AND ")
        let sql = """
        SELECT memory.file_path, memory.title,
               meta.user, meta.scope, meta.type, meta.known_at, meta.effective_at,
               meta.expires_at, meta.ttl_days, meta.importance, meta.use_count,
               meta.last_used_at, meta.status, meta.status_reason
        FROM \(Self.tableName) JOIN memory_meta meta ON meta.file_path = memory.file_path
        \(whereClause)
        ORDER BY meta.importance DESC, meta.last_used_at DESC
        """
        try? db.stream(sql) { row in
            guard let path = row.text(0) else { return true }
            out.append((path, row.text(1) ?? "", Self.readMetaFromOffset(row, start: 2)))
            return true
        }
        return out
    }

    // MARK: 人工/外部软件导航索引

    /// 确定性重建 `_index.md`（调用方须已持有 lock）。
    /// 供外部软件或人工查看、修改记忆：链接指向真实词条文件，编辑/新增/删除
    /// 词条后由 `sync()` 自动更新 FTS5 与本索引。索引文件本身不参与检索。
    private func rebuildIndexLocked() {
        let pages = allPages()
        var counts: [MemWikiStatus: Int] = [:]
        for page in pages { counts[page.2.status, default: 0] += 1 }
        var lines: [String] = [
            "---",
            "title: 记忆 Wiki 索引",
            "type: index",
            "---",
            "",
            "# 记忆 Wiki 索引",
            "",
            "> 本文件由内核按词条确定性重建，供外部软件/人工查看与修改记忆；请勿直接编辑本文件。",
            "",
            "## 使用说明",
            "- 查看：点击下方词条链接读取对应 markdown 原文。",
            "- 修改：编辑对应 `.md`（保留 YAML frontmatter 的 title / tags / type / known_at / effective_at / ttl_days），保存后内核自动增量同步。",
            "- 新增：在本目录新建 `.md`（文件名不要以 `_` 或 `.` 开头），填好 frontmatter 与正文，可用 `[[实体]]` 双链关联其它词条。",
            "- 删除：删除对应 `.md`，FTS5 索引与本目录会自动清理。",
            "- 状态：`active` 正常参与自动注入；`archived` 归档（可主动搜索、不自动注入）；`forgotten` 已过期遗忘（不参与检索）。",
            "- `CONFLICT:` 标记表示该词条与相关记忆存在冲突，需人工复核。",
            "",
            "## 统计",
            "共 \(pages.count) 条（active \(counts[.active] ?? 0) / archived \(counts[.archived] ?? 0) / forgotten \(counts[.forgotten] ?? 0)）",
            "",
        ]
        let typeLabels: [MemWikiType: String] = [
            .profile: "稳定画像（常驻注入）", .preference: "偏好与价值观",
            .correction: "纠正与指令", .constraint: "约束与负面记忆",
            .procedure: "流程与工具配方", .entity: "实体与别名",
            .episode: "情节摘要", .taskStatus: "任务状态",
        ]
        for type in MemWikiType.allCases {
            let group = pages.filter { $0.2.type == type }
            guard !group.isEmpty else { continue }
            lines.append("## \(typeLabels[type] ?? type.rawValue) (\(group.count))")
            lines.append("")
            for page in group {
                let fileName = (page.filePath as NSString).lastPathComponent
                let markdown = readOriginal(filePath: page.filePath) ?? ""
                let record = WikiPageParser.parse(markdown: markdown, filePath: page.filePath)
                let title = record.title
                let tags = record.tags.isEmpty ? "—" : record.tags.joined(separator: ", ")
                let meta = page.2
                lines.append("- [\(title)](\(fileName)) — \(meta.status.rawValue) | 重要度 "
                    + "\(String(format: "%.2f", meta.importance)) | 使用 \(meta.useCount) 次 | "
                    + "TTL \(String(format: "%.1f", meta.ttlDays)) 天 | 标签 \(tags)")
            }
            lines.append("")
        }
        let indexPath = (directory as NSString).appendingPathComponent("_index.md")
        try? AtomicFile.write(lines.joined(separator: "\n"), to: indexPath)
    }

    // MARK: 元数据解析辅助

    private static func parseMeta(markdown: String, type: MemWikiType) -> MemWikiMeta {
        let (frontmatter, _) = WikiPageParser.splitFrontmatter(markdown)
        var fields: [String: String] = [:]
        for line in frontmatter {
            guard let (k, v) = WikiPageParser.parseFrontmatterField(line) else { continue }
            fields[k] = v
        }
        let known = fields["known_at"].flatMap(Self.parseDate) ?? Date()
        let effective = fields["effective_at"].flatMap(Self.parseDate) ?? known
        let ttl = fields["ttl_days"].flatMap(Double.init)
            ?? (fields["type"].flatMap(MemWikiType.init(rawValue:)) ?? type).defaultTTLDays
        return MemWikiMeta(
            user: fields["user"] ?? "",
            scope: fields["scope"] ?? "global",
            type: fields["type"].flatMap(MemWikiType.init(rawValue:)) ?? type,
            knownAt: known, effectiveAt: effective, ttlDays: ttl,
            importance: fields["importance"].flatMap(Double.init) ?? 0.5,
            status: fields["status"].flatMap(MemWikiStatus.init(rawValue:)) ?? .active,
            statusReason: fields["status_reason"] ?? "")
    }

    /// 兼容内核格式（yyyy-MM-dd HH:mm）、ISO8601 与纯日期，方便外部软件编辑 frontmatter。
    private static func parseDate(_ value: String) -> Date? {
        let trimmed = value.trimmingCharacters(in: .whitespacesAndNewlines)
        let formats = ["yyyy-MM-dd HH:mm", "yyyy-MM-dd'T'HH:mm:ss'Z'",
                       "yyyy-MM-dd'T'HH:mm:ss", "yyyy-MM-dd HH:mm:ss", "yyyy-MM-dd"]
        for format in formats {
            let fm = DateFormatter()
            fm.dateFormat = format
            fm.locale = Locale(identifier: "en_US_POSIX")
            if format.hasSuffix("'Z'") { fm.timeZone = TimeZone(secondsFromGMT: 0) }
            if let date = fm.date(from: trimmed) { return date }
        }
        let iso = ISO8601DateFormatter()
        iso.formatOptions = [.withInternetDateTime]
        if let date = iso.date(from: trimmed) { return date }
        iso.formatOptions = [.withInternetDateTime, .withFractionalSeconds]
        return iso.date(from: trimmed)
    }

    private static func writeMeta(_ meta: MemWikiMeta, titleKey: String,
                                  for path: String, db: SQLiteDatabase) throws {
        // 只更新来自 frontmatter 的静态字段；运行时字段（importance/use_count/
        // last_used_at/status/status_reason）由 maintain/recordUse 维护，
        // 避免 CONFLICT 标注或用户编辑触发 sync 时把遗忘/归档/提权状态清零。
        try db.execute("""
        INSERT INTO memory_meta(file_path, title_key, user, scope, type, known_at,
            effective_at, expires_at, ttl_days, importance, use_count, last_used_at,
            status, status_reason)
        VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(file_path) DO UPDATE SET
            title_key = excluded.title_key,
            user = excluded.user, scope = excluded.scope, type = excluded.type,
            known_at = excluded.known_at, effective_at = excluded.effective_at,
            expires_at = excluded.expires_at, ttl_days = excluded.ttl_days
        """, [.text(path), .text(titleKey), .text(meta.user), .text(meta.scope),
              .text(meta.type.rawValue),
              .double(meta.knownAt.timeIntervalSince1970),
              .double(meta.effectiveAt.timeIntervalSince1970),
              .double(meta.expiresAt.timeIntervalSince1970),
              .double(meta.ttlDays), .double(meta.importance), .int(Int64(meta.useCount)),
              .double(meta.lastUsedAt.timeIntervalSince1970),
              .text(meta.status.rawValue), .text(meta.statusReason)])
    }

    private static func readMeta(_ row: SQLiteDatabase.StreamRow) -> MemWikiMeta {
        readMetaFromOffset(row, start: 3)
    }

    private static func readMetaFromOffset(_ row: SQLiteDatabase.StreamRow,
                                          start: Int32) -> MemWikiMeta {
        let status = MemWikiStatus(rawValue: row.text(start + 10) ?? "") ?? .active
        return MemWikiMeta(
            user: row.text(start) ?? "",
            scope: row.text(start + 1) ?? "global",
            type: MemWikiType(rawValue: row.text(start + 2) ?? "") ?? .episode,
            knownAt: Date(timeIntervalSince1970: row.double(start + 3)),
            effectiveAt: Date(timeIntervalSince1970: row.double(start + 4)),
            ttlDays: row.double(start + 6),
            importance: row.double(start + 7),
            useCount: Int(row.int(start + 8)),
            lastUsedAt: Date(timeIntervalSince1970: row.double(start + 9)),
            status: status,
            statusReason: row.text(start + 11) ?? "")
    }

    /// 稳定的内容指纹（FNV-1a 64 位），跨进程可比较，用于增量同步。
    private static func contentHash(_ data: Data) -> String {
        var hash: UInt64 = 0xcbf29ce484222325
        for byte in data {
            hash ^= UInt64(byte)
            hash = hash &* 0x100000001b3
        }
        return String(hash, radix: 16)
    }

    public static func slugify(_ title: String) -> String {
        // 不允许 `_` 开头： memwiki 目录下 `_` 开头的 md 是元信息（_index.md），
        // 记忆词条绝不能覆盖它。
        let allowed = CharacterSet.alphanumerics.union(CharacterSet(charactersIn: "-"))
        let scalar = title.unicodeScalars.map { s -> Character in
            allowed.contains(s) ? Character(s) : "-"
        }
        let raw = String(scalar).replacingOccurrences(of: "-+", with: "-")
            .trimmingCharacters(in: CharacterSet(charactersIn: "-"))
        return raw.isEmpty ? "memory-\(UUID().uuidString.prefix(8))" : String(raw.prefix(80))
    }
}

private extension NSLock {
    func withLock<T>(_ body: () throws -> T) rethrows -> T {
        lock(); defer { unlock() }; return try body()
    }
}
