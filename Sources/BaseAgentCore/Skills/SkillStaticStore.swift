import Foundation

/// 技能混合检索命中（blink int8 稠密 + shimmer-multilingual 稀疏加权 RRF）。
public struct SkillSearchHit: Sendable, Equatable {
    public let skillKey: String
    public let name: String
    public let description: String
    public let keywords: [String]
    public let tags: [String]
    public let directory: String
    public let entry: String
    public let score: Double
    public let denseScore: Double
    public let sparseScore: Double

    public init(skillKey: String, name: String, description: String,
                keywords: [String], tags: [String], directory: String, entry: String,
                score: Double, denseScore: Double, sparseScore: Double) {
        self.skillKey = skillKey
        self.name = name
        self.description = description
        self.keywords = keywords
        self.tags = tags
        self.directory = directory
        self.entry = entry
        self.score = score
        self.denseScore = denseScore
        self.sparseScore = sparseScore
    }
}

/// 技能静态向量库：技能扫描/索引直接入库，不再使用 `_index.json` / `skill_vectors.json`。
///
/// SQLite 表：
/// - `skill_meta`：模型/维度签名；
/// - `skills`：每技能一条记录（名称、描述、关键词、tags、路径、入口、正文、指纹）；
/// - `skill_vectors_static`：blink 256 维对称 int8 稠密向量（vec0 int8[256] cosine）；
/// - `skill_shimmer_vectors`：shimmer-multilingual 稀疏向量（indices/values blob）。
///
/// 检索：blink 查询向量 int8 KNN + shimmer 稀疏点积，按 60%/40% 加权 RRF 融合，返回 top3。
public final class SkillStaticStore: @unchecked Sendable {
    public static let denseDimension = 256
    public static let denseWeight = 0.6
    public static let sparseWeight = 0.4
    public static let rrfK = 60
    public static let defaultTopK = 3

    private static let dimensionKey = "skill_blink_dimension"
    private static let modelKey = "skill_static_model_id"
    private static let shimmerKey = "skill_shimmer_model_id"

    private let db: SQLiteDatabase
    private let lock = NSRecursiveLock()

    public init(dbPath: String) throws {
        let dir = (dbPath as NSString).deletingLastPathComponent
        try FileManager.default.createDirectory(atPath: dir, withIntermediateDirectories: true)
        self.db = try SQLiteDatabase(path: dbPath, readOnly: false)
        try ensureSchemaLocked()
    }

    public func close() {
        db.close()
    }

    private func ensureSchemaLocked() throws {
        lock.lock(); defer { lock.unlock() }
        try db.execScript("""
        CREATE TABLE IF NOT EXISTS skill_meta (
            key TEXT PRIMARY KEY, value TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS skills (
            rowid INTEGER PRIMARY KEY AUTOINCREMENT,
            skill_key TEXT NOT NULL UNIQUE,
            name TEXT NOT NULL,
            description TEXT NOT NULL DEFAULT '',
            keywords TEXT NOT NULL DEFAULT '[]',
            tags TEXT NOT NULL DEFAULT '[]',
            directory TEXT NOT NULL,
            entry TEXT NOT NULL DEFAULT 'SKILL.md',
            text TEXT NOT NULL DEFAULT '',
            fingerprint TEXT NOT NULL DEFAULT '',
            updated_at REAL NOT NULL
        );
        """)
    }

    /// 表/模型签名变化时重建派生向量表（不影响 skills 元数据表）。
    private func ensureVectorTablesLocked(blinkID: String, shimmerID: String) throws {
        lock.lock(); defer { lock.unlock() }
        let storedDim = try? db.scalar(
            "SELECT value FROM skill_meta WHERE key = ?", [.text(Self.dimensionKey)]).stringValue
        let storedBlink = try? db.scalar(
            "SELECT value FROM skill_meta WHERE key = ?", [.text(Self.modelKey)]).stringValue
        let storedShimmer = try? db.scalar(
            "SELECT value FROM skill_meta WHERE key = ?", [.text(Self.shimmerKey)]).stringValue
        if storedDim != String(Self.denseDimension) || storedBlink != blinkID {
            try db.execute("DROP TABLE IF EXISTS skill_vectors_static")
            try db.execute("""
            CREATE VIRTUAL TABLE IF NOT EXISTS skill_vectors_static
            USING vec0(embedding int8[\(Self.denseDimension)] distance_metric=cosine)
            """)
        }
        if storedShimmer != shimmerID {
            try db.execute("DROP TABLE IF EXISTS skill_shimmer_vectors")
        }
        try db.execute("""
        CREATE TABLE IF NOT EXISTS skill_shimmer_vectors (
            rowid INTEGER PRIMARY KEY,
            model_id TEXT NOT NULL,
            indices BLOB NOT NULL,
            vec_values BLOB NOT NULL,
            dim INTEGER NOT NULL
        );
        """)
        for (key, value) in [(Self.dimensionKey, String(Self.denseDimension)),
                             (Self.modelKey, blinkID),
                             (Self.shimmerKey, shimmerID)] {
            try db.execute(
                "INSERT INTO skill_meta(key, value) VALUES(?, ?) "
                    + "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                [.text(key), .text(value)])
        }
    }

    /// 编码输入：名称 + 描述 + 关键词 + tags + When to use + Examples（按技能整条编码）。
    public static func encodeText(_ skill: Skill) -> String {
        let examplePrefix = String(skill.examples.prefix(2000))
        return [skill.name, skill.description,
                skill.keywords.joined(separator: " "), skill.tags.joined(separator: " "),
                skill.whenToUse, examplePrefix]
            .filter { !$0.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty }
            .joined(separator: "\n")
    }

    /// 扫描结果增量同步入库：指纹未变跳过，变化则更新两路向量，已删除技能清理。
    /// 返回本次新增/更新的技能数。
    @discardableResult
    public func sync(skills: [Skill],
                     blink: BlinkStaticEmbedding,
                     shimmer: ShimmerSparseEmbedding) async throws -> Int {
        let blinkID = "blink-multilingual-64M-onnx-int8|v1"
        let shimmerID = shimmer.modelID
        try ensureVectorTablesLocked(blinkID: blinkID, shimmerID: shimmerID)

        lock.lock()
        let existing: [String: String]
        do {
            let rows = try db.query("SELECT skill_key, fingerprint FROM skills")
            var map: [String: String] = [:]
            for row in rows {
                if let key = row["skill_key"]?.stringValue {
                    map[key] = row["fingerprint"]?.stringValue ?? ""
                }
            }
            existing = map
        } catch {
            lock.unlock()
            throw error
        }

        let changed = skills.filter { existing[$0.absolutePath] != $0.fingerprint }
        let validKeys = Set(skills.map(\.absolutePath))
        let removedKeys = Set(existing.keys).subtracting(validKeys)
        lock.unlock()

        // 在锁外做 ONNX 编码，避免阻塞查询；只在写库时加锁。
        var encoded: [(skill: Skill, dense: [Float], sparse: ShimmerSparseVector)] = []
        for skill in changed {
            let text = Self.encodeText(skill)
            guard !text.isEmpty else { continue }
            let dense = try await Task.detached(priority: .utility) {
                try blink.encode([text]).first
            }.value ?? []
            guard dense.count == Self.denseDimension else { continue }
            let sparse = try await Task.detached(priority: .utility) {
                try shimmer.encodeDocument(text)
            }.value
            encoded.append((skill, dense, sparse))
        }

        lock.lock(); defer { lock.unlock() }
        try db.transaction {
            for key in removedKeys {
                guard let row = try db.query(
                    "SELECT rowid FROM skills WHERE skill_key = ?", [.text(key)]).first,
                    let rowID = row["rowid"]?.intValue else { continue }
                try db.execute("DELETE FROM skill_vectors_static WHERE rowid = ?", [.int(rowID)])
                try db.execute("DELETE FROM skill_shimmer_vectors WHERE rowid = ?", [.int(rowID)])
                try db.execute("DELETE FROM skills WHERE rowid = ?", [.int(rowID)])
            }
            let now = Date().timeIntervalSince1970
            for item in encoded {
                let skill = item.skill
                try db.execute("""
                INSERT INTO skills(skill_key, name, description, keywords, tags,
                                   directory, entry, text, fingerprint, updated_at)
                VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(skill_key) DO UPDATE SET
                    name = excluded.name, description = excluded.description,
                    keywords = excluded.keywords, tags = excluded.tags,
                    directory = excluded.directory, entry = excluded.entry,
                    text = excluded.text, fingerprint = excluded.fingerprint,
                    updated_at = excluded.updated_at
                """, [
                    .text(skill.absolutePath), .text(skill.name), .text(skill.description),
                    .text(Self.jsonString(skill.keywords)), .text(Self.jsonString(skill.tags)),
                    .text(skill.directory), .text(skill.entry), .text(skill.body),
                    .text(skill.fingerprint), .double(now),
                ])
                let rowID = try db.scalar(
                    "SELECT rowid FROM skills WHERE skill_key = ?",
                    [.text(skill.absolutePath)]).intValue
                guard let rowID else { continue }
                let denseBlob = VectorEncoder.encode(VectorCodec.normalize(item.dense), as: .int8)
                try db.execute("DELETE FROM skill_vectors_static WHERE rowid = ?", [.int(rowID)])
                try db.execute(
                    "INSERT INTO skill_vectors_static(rowid, embedding) VALUES(?, vec_int8(?))",
                    [.int(rowID), .blob(denseBlob)])
                try db.execute("""
                INSERT OR REPLACE INTO skill_shimmer_vectors
                (rowid, model_id, indices, vec_values, dim) VALUES(?, ?, ?, ?, ?)
                """, [
                    .int(rowID), .text(shimmerID),
                    .blob(ShimmerSparseRetriever.encodeInt64(item.sparse.indices)),
                    .blob(ShimmerSparseRetriever.encodeFloat(item.sparse.values)),
                    .int(Int64(ShimmerSparseEmbedding.dimension)),
                ])
            }
        }
        return encoded.count
    }

    /// 查询：blink int8 KNN + shimmer 稀疏点积 → 加权 RRF（0.6/0.4）→ topK。
    public func search(query: String, topK: Int = SkillStaticStore.defaultTopK,
                       blink: BlinkStaticEmbedding,
                       shimmer: ShimmerSparseEmbedding) async throws -> [SkillSearchHit] {
        let q = query.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !q.isEmpty else { return [] }
        let n = max(1, min(topK, 10))
        let recall = max(n * 5, 50)

        let denseVector = try await Task.detached(priority: .userInitiated) {
            try blink.encode([q]).first
        }.value ?? []
        let sparseVector = try await Task.detached(priority: .userInitiated) {
            try shimmer.encodeQuery(q)
        }.value

        lock.lock(); defer { lock.unlock() }
        var denseCandidates: [(Int64, Double)] = []
        if denseVector.count == Self.denseDimension {
            let blob = VectorEncoder.encode(VectorCodec.normalize(denseVector), as: .int8)
            let rows = try db.query(
                "SELECT rowid, distance FROM skill_vectors_static "
                    + "WHERE embedding MATCH vec_int8(?) AND k = ? ORDER BY distance",
                [.blob(blob), .int(Int64(recall))])
            denseCandidates = rows.compactMap { row in
                guard let rowID = row["rowid"]?.intValue else { return nil }
                let distance = row["distance"]?.doubleValue ?? 2.0
                return (rowID, VectorElementType.int8.similarity(
                    distance: distance, dimension: Self.denseDimension))
            }
        }

        var sparseCandidates: [(Int64, Double)] = []
        let sparseRows = try db.query(
            "SELECT rowid, indices, vec_values FROM skill_shimmer_vectors")
        for row in sparseRows {
            guard let rowID = row["rowid"]?.intValue,
                  let indicesBlob = row["indices"]?.dataValue,
                  let valuesBlob = row["vec_values"]?.dataValue else { continue }
            let indices = ShimmerSparseRetriever.decodeInt64(indicesBlob)
            let values = ShimmerSparseRetriever.decodeFloat(valuesBlob)
            let doc = ShimmerSparseVector(indices: indices, values: values)
            let score = Double(sparseVector.dot(doc))
            if score > 0 { sparseCandidates.append((rowID, score)) }
        }
        sparseCandidates.sort {
            if $0.1 != $1.1 { return $0.1 > $1.1 }
            return $0.0 < $1.0
        }
        sparseCandidates = Array(sparseCandidates.prefix(recall))

        // 加权 RRF：score(d) = Σ w_channel / (k + rank + 1)
        let k = Double(Self.rrfK)
        var fused: [Int64: Double] = [:]
        var denseScores: [Int64: Double] = [:]
        var sparseScores: [Int64: Double] = [:]
        for (rank, candidate) in denseCandidates.enumerated() {
            fused[candidate.0, default: 0] += Self.denseWeight / (k + Double(rank + 1))
            denseScores[candidate.0] = candidate.1
        }
        for (rank, candidate) in sparseCandidates.enumerated() {
            fused[candidate.0, default: 0] += Self.sparseWeight / (k + Double(rank + 1))
            sparseScores[candidate.0] = candidate.1
        }
        let ranked = fused.sorted { $0.value > $1.value }.prefix(n)
        guard !ranked.isEmpty else { return [] }

        var hits: [SkillSearchHit] = []
        for (rowID, rrf) in ranked {
            guard let row = try db.query(
                "SELECT * FROM skills WHERE rowid = ?", [.int(rowID)]).first else { continue }
            hits.append(SkillSearchHit(
                skillKey: row["skill_key"]?.stringValue ?? "",
                name: row["name"]?.stringValue ?? "",
                description: row["description"]?.stringValue ?? "",
                keywords: Self.parseJSONList(row["keywords"]?.stringValue),
                tags: Self.parseJSONList(row["tags"]?.stringValue),
                directory: row["directory"]?.stringValue ?? "",
                entry: row["entry"]?.stringValue ?? "SKILL.md",
                score: rrf,
                denseScore: denseScores[rowID] ?? 0,
                sparseScore: sparseScores[rowID] ?? 0))
        }
        return hits
    }

    /// 供测试/诊断：已入库技能数。
    public func count() throws -> Int {
        lock.lock(); defer { lock.unlock() }
        let rows = try db.query("SELECT COUNT(*) AS n FROM skills")
        return rows.first?["n"]?.intValue.map { Int($0) } ?? 0
    }

    private static func jsonString(_ list: [String]) -> String {
        guard let data = try? JSONEncoder().encode(list),
              let text = String(data: data, encoding: .utf8) else { return "[]" }
        return text
    }

    private static func parseJSONList(_ text: String?) -> [String] {
        guard let text, let data = text.data(using: .utf8),
              let list = try? JSONSerialization.jsonObject(with: data) as? [Any] else { return [] }
        return list.compactMap { $0 as? String }
    }
}

// MARK: - 技能静态检索模型按需自下载

/// 技能混合检索依赖的 blink（稠密）与 shimmer（稀疏）模型清单。
/// 与 `RequiredModelCatalog.models(for:)` 的目录/仓库/白名单完全同源，
/// 即使这两个模型未出现在启动清单里（例如用户关闭了 `rag_shimmer_enabled`），
/// skill tool 真正用到静态检索时仍能按同一落点补齐。
public enum SkillStaticModelCatalog {
    public static func requiredModels(config: AgentConfig) -> [RequiredModel] {
        let blinkRepo = "\(HFModelDownloader.repoOwner)/blink-multilingual-64M-onnx-int8"
        let shimmerRepo = "\(HFModelDownloader.repoOwner)/shimmer-multilingual-onnx-int8"
        let catalog = RequiredModelCatalog.models(for: config)
        let blink = catalog.first { $0.repo == blinkRepo } ?? RequiredModel(
            kind: "语义切片", repo: blinkRepo,
            directory: BlinkStaticEmbedding.modelDirectory()
                ?? BlinkStaticEmbedding.downloadDirectory(),
            allowedWeightNames: ["model.onnx"])
        let shimmer = catalog.first { $0.repo == shimmerRepo } ?? RequiredModel(
            kind: "稀疏检索", repo: shimmerRepo,
            directory: ShimmerSparseEmbedding.resolveDirectory(config: config)
                ?? ShimmerSparseEmbedding.downloadDirectory(config: config),
            allowedWeightNames: ["model.onnx"])
        return [blink, shimmer]
    }

    /// 按「权重 + tokenizer.json」判定缺失（与 RequiredModelCatalog.isComplete 同源）。
    public static func missingModels(config: AgentConfig) -> [RequiredModel] {
        requiredModels(config: config).filter { !RequiredModelCatalog.isComplete($0) }
    }
}

/// blink / shimmer 按需自下载器：与 `MeteorDecisionScorer.ensureDownloaded`
/// 同源，复用 `HFModelDownloader` 断点续传 + `RequiredModelCatalog.scopedFiles`。
///
/// 背景：此前 skill tool 用到静态混合检索时，Shimmer 缺失只会抛
/// `ShimmerError.modelNotFound` 并被吞掉回退词面扫描，既不提示也不下载；
/// 启用 `rag_shimmer_enabled` 后可能长期没有稀疏模型。现在只要
/// `auto_download_missing_models` 开启，首次检索即自动补齐并复用已下好的模型。
public final class SkillStaticModelDownloader: @unchecked Sendable {
    public typealias DownloadHandler = @Sendable (
        _ models: [RequiredModel], _ status: @Sendable (String) -> Void
    ) async throws -> Void

    /// 下载失败后的冷却时间：网络不可用时避免每轮对话都卡 10~20s 重试。
    private static let failureCooldown: TimeInterval = 60

    private let config: AgentConfig
    private let lock = NSLock()
    private var statusHandler: (@Sendable (String) -> Void)?
    private let runner: DownloadHandler
    private var task: Task<Void, Error>?
    private var lastFailureAt: Date?

    public init(config: AgentConfig,
                statusHandler: (@Sendable (String) -> Void)? = nil,
                runner: DownloadHandler? = nil) {
        self.config = config
        self.statusHandler = statusHandler
        self.runner = runner ?? Self.defaultRunner
    }

    public var downloadStatusHandler: (@Sendable (String) -> Void)? {
        get { lock.lock(); defer { lock.unlock() }; return statusHandler }
        set { lock.lock(); statusHandler = newValue; lock.unlock() }
    }

    /// 单飞下载：并发的多次 skill 检索只触发一次下载；失败后 60s 冷却，
    /// 避免网络不可用时每轮对话都重复 3×3 次重试拖慢响应。
    public func ensureReady() async throws {
        lock.lock()
        let cooldownActive: Bool = {
            if let lastFailureAt,
               Date().timeIntervalSince(lastFailureAt) < Self.failureCooldown {
                return true
            }
            return false
        }()
        lock.unlock()
        if cooldownActive { return }

        let missing = SkillStaticModelCatalog.missingModels(config: config)
        guard !missing.isEmpty else {
            lock.lock(); lastFailureAt = nil; lock.unlock()
            return
        }
        guard config.autoDownloadMissingModels else {
            AgentLog.warning("[skill] 静态检索模型缺失且已关闭自动下载："
                + missing.map(\.repo).joined(separator: ", ")
                + "（回退词面扫描）")
            return
        }
        let report = downloadStatusHandler
        do {
            try await withTaskLock(missing: missing, report: report)
            lock.lock(); lastFailureAt = nil; lock.unlock()
        } catch {
            lock.lock(); lastFailureAt = Date(); lock.unlock()
            throw error
        }
    }

    private func withTaskLock(missing: [RequiredModel],
                              report: (@Sendable (String) -> Void)?) async throws {
        lock.lock()
        if let task {
            lock.unlock()
            try await task.value
            return
        }
        let task = Task { [runner] in
            try await runner(missing) { text in report?(text) }
        }
        self.task = task
        lock.unlock()
        defer {
            lock.lock()
            if let current = self.task, current == task { self.task = nil }
            lock.unlock()
        }
        try await task.value
    }

    /// 真实下载：与 AppModel.runModelDownload 同语义，只拉运行时要读的文件。
    public static let defaultRunner: DownloadHandler = { models, status in
        let downloader = HFModelDownloader()
        for model in models {
            try Task.checkCancellation()
            let listed = try await downloader.listNeededFiles(repo: model.repo)
            let files = RequiredModelCatalog.scopedFiles(for: model, in: listed)
            guard !files.isEmpty else {
                throw AgentError.storage("技能模型仓库清单为空：\(model.repo)")
            }
            let total = files.reduce(Int64(0)) { $0 + $1.size }
            status("正在自动下载技能检索模型 \(model.repo)…")
            AgentLog.info("[skill] 自动下载缺失模型 repo=\(model.repo) "
                + "dir=\(model.directory.path) files=\(files.count)")
            for file in files {
                try Task.checkCancellation()
                status("下载 \(model.repo)/\(file.path)（\(file.size / 1_048_576)MB / 共 \(total / 1_048_576)MB）")
                try await downloader.download(
                    repo: model.repo, file: file, into: model.directory
                ) { _, _ in }
            }
            guard RequiredModelCatalog.isComplete(model) else {
                throw AgentError.storage(
                    "\(model.repo) 下载完成后仍缺少权重或 tokenizer.json")
            }
            status("技能检索模型已就绪：\(model.repo)")
            AgentLog.info("[skill] 缺失模型已就绪 repo=\(model.repo)")
        }
    }
}

/// 技能静态向量检索器：封装 blink/shimmer 模型加载、扫描增量入库与混合检索。
/// 替换旧 `SkillIndex`（_index.json）与 `SkillRetriever`（skill_vectors.json）。
public final class SkillStaticRetriever: @unchecked Sendable {
    private let config: AgentConfig
    private let manager: SkillManager
    private let store: SkillStaticStore
    private let downloader: SkillStaticModelDownloader
    private let lock = NSLock()
    private var blink: BlinkStaticEmbedding?
    private var shimmer: ShimmerSparseEmbedding?
    private var stale = true
    private var syncing = false

    public init(config: AgentConfig, manager: SkillManager,
                downloadStatusHandler: (@Sendable (String) -> Void)? = nil,
                downloadRunner: SkillStaticModelDownloader.DownloadHandler? = nil) throws {
        self.config = config
        self.manager = manager
        let dbPath = URL(fileURLWithPath: manager.skillsDirectory)
            .deletingLastPathComponent()
            .appendingPathComponent("skills.sqlite").path
        self.store = try SkillStaticStore(dbPath: dbPath)
        self.downloader = SkillStaticModelDownloader(
            config: config, statusHandler: downloadStatusHandler, runner: downloadRunner)
    }

    /// App 侧可热接状态回调（如刷新状态栏与 missingDefaultModels）。
    public var downloadStatusHandler: (@Sendable (String) -> Void)? {
        get { downloader.downloadStatusHandler }
        set { downloader.downloadStatusHandler = newValue }
    }

    public func markStale() {
        lock.lock(); stale = true; lock.unlock()
    }

    public func close() {
        store.close()
    }

    private func models() async throws -> (BlinkStaticEmbedding, ShimmerSparseEmbedding) {
        // 已加载时直接复用，跳过每轮全量模型的目录 stat / catalog 解析。
        lock.lock()
        if let blink, let shimmer {
            lock.unlock()
            return (blink, shimmer)
        }
        lock.unlock()
        // 首次使用时补齐 blink/shimmer；已就绪时仅做一次目录 stat，不触发网络。
        try await downloader.ensureReady()
        lock.lock(); defer { lock.unlock() }
        if let blink, let shimmer { return (blink, shimmer) }
        guard let blinkDir = BlinkStaticEmbedding.modelDirectory() else {
            throw AgentError.storage("blink 静态向量模型未就绪")
        }
        guard let shimmerDir = ShimmerSparseEmbedding.resolveDirectory(config: config) else {
            throw ShimmerError.modelNotFound(config.ragShimmerModelPath)
        }
        let b = try BlinkStaticEmbedding(modelDirectory: blinkDir)
        let s = try ShimmerSparseEmbedding(modelDirectory: shimmerDir)
        blink = b
        shimmer = s
        return (b, s)
    }

    /// 每次检索前确保扫描结果与 SQLite 索引一致（指纹增量）。
    private func ensureSynced() async throws -> (BlinkStaticEmbedding, ShimmerSparseEmbedding) {
        let (b, s) = try await models()
        let needsSync: Bool = {
            lock.lock(); defer { lock.unlock() }
            return stale
        }()
        if needsSync {
            let shouldRun: Bool = {
                lock.lock(); defer { lock.unlock() }
                if syncing { return false }
                syncing = true
                return true
            }()
            if shouldRun {
                defer {
                    lock.lock(); syncing = false; stale = false; lock.unlock()
                }
                let skills = manager.scan(force: true)
                _ = try await store.sync(skills: skills, blink: b, shimmer: s)
            }
        }
        return (b, s)
    }

    /// 混合检索：blink int8 稠密 + shimmer 稀疏加权 RRF，返回 top3。
    public func search(query: String, topK: Int = SkillStaticStore.defaultTopK) async -> [SkillSearchHit] {
        do {
            let (b, s) = try await ensureSynced()
            return try await store.search(query: query, topK: topK, blink: b, shimmer: s)
        } catch {
            AgentLog.warning("[skill] 静态混合检索失败（blink/shimmer 未就绪或下载失败），"
                + "回退空结果：\(error.localizedDescription)")
            return []
        }
    }

    /// 按命中路径解析技能目录，供 load 使用。
    public func resolveSkillDirectory(_ path: String) -> String? {
        manager.resolveSkillDirectory(path)
    }
}
