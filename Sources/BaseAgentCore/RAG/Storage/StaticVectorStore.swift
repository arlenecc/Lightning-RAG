import Foundation

/// 静态向量模式的主 embedding provider：blink 256 维 int8 静态词向量。
/// 只用于打开切片库/维护 pending 队列；稠密检索走 StaticVectorStore。
public final class StaticBlinkEmbeddingProvider: EmbeddingProvider, @unchecked Sendable {
    public let identifier = "local:static:blink-256-int8"
    public let dimension = StaticVectorStore.dimension
    public let maxConcurrentRuns = 1
    public var isAvailable: Bool { (try? resolved()) != nil }

    private let lock = NSLock()
    private var model: BlinkStaticEmbedding?

    public init() {}

    private func resolved() throws -> BlinkStaticEmbedding {
        lock.lock(); defer { lock.unlock() }
        if let model { return model }
        guard let dir = BlinkStaticEmbedding.modelDirectory() else {
            throw AgentError.storage("blink 静态向量模型未就绪")
        }
        let loaded = try BlinkStaticEmbedding(modelDirectory: dir)
        model = loaded
        return loaded
    }

    public func embedDocuments(_ texts: [String]) async throws -> [[Float]] {
        let model = try resolved()
        return try await Task.detached(priority: .userInitiated) {
            try model.encode(texts)
        }.value
    }

    public func embedQuery(_ text: String) async throws -> [Float] {
        try await embedDocuments([text]).first
            ?? Array(repeating: 0, count: dimension)
    }
}

/// 静态向量检索模式的稠密向量库。
///
/// 与原 `chunk_vectors` 并列存放在同一个 `index.sqlite` 中，用 blink
/// 静态词向量（256 维，对称 int8 量化）编码切片，rowid 与 `chunks` 对齐。
/// 入库/回填队列沿用 `pending_embeddings`，与向量检索模式的切片链路统一。
public final class StaticVectorStore: @unchecked Sendable {
    public static let tableName = "chunk_vectors_static"
    /// blink-multilingual-64M 的原生维度。
    public static let dimension = 256
    public static let modelID = "blink-multilingual-64M-onnx-int8|v1"

    private static let dimensionKey = "static_dimension"
    private static let modelIDKey = "static_model_id"

    private let dbPath: String
    private let db: SQLiteDatabase
    private let lock = NSRecursiveLock()

    public init(dbPath: String) throws {
        self.dbPath = dbPath
        self.db = try SQLiteDatabase(path: dbPath, readOnly: false)
        try ensureTableLocked()
    }

    /// 表/模型签名不一致时直接重建该派生表，不影响正文与 FTS。
    private func ensureTableLocked() throws {
        lock.lock(); defer { lock.unlock() }
        let storedDimension = try? db.scalar(
            "SELECT value FROM meta WHERE key = ?", [.text(Self.dimensionKey)]).stringValue
        let storedModel = try? db.scalar(
            "SELECT value FROM meta WHERE key = ?", [.text(Self.modelIDKey)]).stringValue
        let matches = storedDimension == String(Self.dimension) && storedModel == Self.modelID
        if !matches {
            try db.execute("DROP TABLE IF EXISTS \(Self.tableName)")
        }
        try db.execute("""
        CREATE VIRTUAL TABLE IF NOT EXISTS \(Self.tableName)
        USING vec0(embedding int8[\(Self.dimension)] distance_metric=cosine)
        """)
        for (key, value) in [(Self.dimensionKey, String(Self.dimension)),
                             (Self.modelIDKey, Self.modelID)] {
            try db.execute(
                "INSERT INTO meta(key, value) VALUES(?, ?) "
                    + "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                [.text(key), .text(value)])
        }
    }

    /// 已写入静态向量的切片数。
    public func indexedCount() throws -> Int {
        lock.lock(); defer { lock.unlock() }
        let rows = try db.query("SELECT COUNT(*) AS n FROM \(Self.tableName)")
        return rows.first?["n"]?.intValue.map { Int($0) } ?? 0
    }

    /// 写一条静态向量并从共享 pending 队列出队。
    public func fillPending(rowID: Int64, vector: [Float]) throws {
        guard vector.count == Self.dimension else {
            throw AgentError.storage("静态向量维度 \(vector.count) != \(Self.dimension)")
        }
        lock.lock(); defer { lock.unlock() }
        let blob = VectorEncoder.encode(VectorCodec.normalize(vector), as: .int8)
        try db.transaction {
            try db.execute("DELETE FROM \(Self.tableName) WHERE rowid = ?", [.int(rowID)])
            try db.execute(
                "INSERT INTO \(Self.tableName)(rowid, embedding) VALUES(?, vec_int8(?))",
                [.int(rowID), .blob(blob)])
            try db.execute("DELETE FROM pending_embeddings WHERE rowid = ?", [.int(rowID)])
        }
    }

    /// 把「有正文但既无静态向量、也不在 pending」的切片补入队列。
    @discardableResult
    public func enqueueMissing() throws -> Int {
        lock.lock(); defer { lock.unlock() }
        return try db.execute("""
        INSERT OR IGNORE INTO pending_embeddings(rowid, source, chunk_index, created_at)
        SELECT c.rowid, c.source, c.chunk_index, ?
        FROM chunks c
        LEFT JOIN \(Self.tableName) s ON s.rowid = c.rowid
        WHERE s.rowid IS NULL
        """, [.double(Date().timeIntervalSince1970)])
    }

    /// 清空静态向量派生表（显式重建时用）。
    public func clearIndex() throws {
        lock.lock(); defer { lock.unlock() }
        try db.execute("DELETE FROM \(Self.tableName)")
    }

    /// blink 查询向量的 KNN 候选，返回 (rowid, 余弦相似度)。
    public func candidates(vector: [Float], topK: Int) throws -> [(Int64, Double)] {
        guard topK > 0 else { return [] }
        guard vector.count == Self.dimension else {
            throw AgentError.storage("静态查询向量维度 \(vector.count) != \(Self.dimension)")
        }
        lock.lock(); defer { lock.unlock() }
        let blob = VectorEncoder.encode(VectorCodec.normalize(vector), as: .int8)
        let rows = try db.query(
            "SELECT rowid, distance FROM \(Self.tableName) "
                + "WHERE embedding MATCH vec_int8(?) AND k = ? ORDER BY distance",
            [.blob(blob), .int(Int64(topK))])
        return rows.compactMap { row in
            guard let rowID = row["rowid"]?.intValue else { return nil }
            let distance = row["distance"]?.doubleValue ?? 2.0
            return (rowID, VectorElementType.int8.similarity(distance: distance,
                                                             dimension: Self.dimension))
        }
    }
}
