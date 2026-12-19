import Foundation

/// Persistent sparse index for `shimmer-multilingual` ONNX int8.
///
/// The index stores one compact sparse vector per chunk rowid in the same
/// SQLite file as the vector/FTS index. Search is fully offline: ONNX encodes
/// the query, then dot products run against the stored document vectors.
/// This is intentionally a simple linear scan; for very large corpora a
/// sparse inverted index/ANN can replace `loadDocuments` later without
/// changing the public API.
public final class ShimmerSparseRetriever: @unchecked Sendable {
    private struct IndexedDoc {
        let rowID: Int64
        let source: String
        let indices: [Int64]
        let values: [Float]
    }

    public static let tableName = "chunk_shimmer_vectors"
    /// Keep the decoded index in memory only for modest corpora. Large corpora
    /// are re-read from SQLite instead of pinning hundreds of MB in RAM.
    private static let maxCachedDocs = 20_000
    private static let hydrateBatchSize = 400

    private let model: ShimmerSparseEmbedding
    private let db: SQLiteDatabase
    private let canWrite: Bool
    private let modelID: String
    private let lock = NSLock()
    private var cachedDocs: [IndexedDoc]?
    private var cachedModelID: String?

    public init(modelDirectory: URL, indexPath: String) throws {
        self.model = try ShimmerSparseEmbedding(modelDirectory: modelDirectory)
        let writable = FileManager.default.isWritableFile(atPath: indexPath)
        self.db = try SQLiteDatabase(path: indexPath, readOnly: !writable)
        self.canWrite = writable
        self.modelID = Self.makeModelID(modelDirectory: modelDirectory,
                                        maxLength: model.maxLength)
        if writable { try createTable() }
    }

    public convenience init(config: AgentConfig, indexPath: String) throws {
        guard let directory = ShimmerSparseEmbedding.resolveDirectory(config: config) else {
            throw ShimmerError.modelNotFound(config.ragShimmerModelPath)
        }
        try self.init(modelDirectory: directory, indexPath: indexPath)
    }

    /// 尚未建稀疏索引的切片 rowid（增量建索引用）。
    public func missingRowIDs() throws -> [Int64] {
        let rows = try db.query("""
        SELECT c.rowid FROM chunks c
        LEFT JOIN \(Self.tableName) s ON s.rowid = c.rowid AND s.model_id = ?
        WHERE s.rowid IS NULL ORDER BY c.rowid
        """, [.text(modelID)])
        return rows.compactMap { $0["rowid"]?.intValue }
    }

    /// 为所有尚未建索引的切片增量补建稀疏向量（返回本轮处理数）。
    @discardableResult
    public func indexMissing(limit: Int = 500) throws -> Int {
        let missing = try missingRowIDs()
        guard !missing.isEmpty else { return 0 }
        let target = Array(missing.prefix(max(1, limit)))
        let placeholders = Array(repeating: "?", count: target.count).joined(separator: ",")
        let rows = try db.query(
            "SELECT rowid, text FROM chunks WHERE rowid IN (\(placeholders))",
            target.map { SQLValue.int($0) })
        var done = 0
        for row in rows {
            guard let rowID = row["rowid"]?.intValue, let text = row["text"]?.stringValue else {
                continue
            }
            try upsert(rowID: rowID, text: text)
            done += 1
        }
        return done
    }

    /// 增量写入一条切片的稀疏向量。
    public func upsert(rowID: Int64, text: String) throws {
        guard canWrite else { throw AgentError.storage("shimmer 索引不可写：\(db.path)") }
        let vector = try model.encodeDocument(text)
        try db.transaction {
            try insertVector(rowID: rowID, vector: vector)
        }
        resetCache()
    }

    /// Number of rows indexed for the current model.
    public func indexedCount() throws -> Int {
        let rows = try db.query(
            "SELECT COUNT(*) AS n FROM \(Self.tableName) WHERE model_id = ?",
            [.text(modelID)])
        return rows.first?["n"]?.intValue.map { Int($0) } ?? 0
    }

    /// Rebuild all sparse document vectors from the `chunks` table.
    /// Rows are streamed and inserted in one transaction, so memory stays
    /// bounded even for large knowledge bases.
    @discardableResult
    public func rebuildIndex(progress: ((Int, Int) -> Bool)? = nil) throws -> Int {
        guard canWrite else { throw AgentError.storage("shimmer 索引不可写：\(db.path)") }
        let countRows = try db.query("SELECT COUNT(*) AS n FROM chunks")
        let total = countRows.first?["n"]?.intValue.map { Int($0) } ?? 0
        guard total > 0 else { return 0 }

        var processed = 0
        try db.execute("BEGIN IMMEDIATE")
        do {
            try db.execute("DELETE FROM \(Self.tableName) WHERE model_id = ?", [.text(modelID)])
            try db.stream("SELECT rowid, text FROM chunks ORDER BY rowid") { row in
                guard let text = row.text(1) else { return true }
                let vector = try model.encodeDocument(text)
                try insertVector(rowID: row.int(0), vector: vector)
                processed += 1
                if let progress, progress(processed, total) {
                    throw AgentError.storage("shimmer 索引构建被取消")
                }
                return true
            }
            try db.execute("COMMIT")
        } catch {
            _ = try? db.execute("ROLLBACK")
            throw error
        }

        resetCache()
        return processed
    }

    /// Delete stored vectors for this model.
    public func clearIndex() throws {
        guard canWrite else { throw AgentError.storage("shimmer 索引不可写：\(db.path)") }
        try db.execute("DELETE FROM \(Self.tableName) WHERE model_id = ?", [.text(modelID)])
        resetCache()
    }

    /// 删除已被移除/去重切片的陈旧稀疏向量（rowid 已不在 chunks 中）。
    /// 入库后同步补建索引前调用，保证索引与当前切片集合完全一致。
    @discardableResult
    public func pruneStale() throws -> Int {
        guard canWrite else { throw AgentError.storage("shimmer 索引不可写：\(db.path)") }
        let removed = try db.execute("""
        DELETE FROM \(Self.tableName) WHERE model_id = ?
        AND rowid NOT IN (SELECT rowid FROM chunks)
        """, [.text(modelID)])
        if removed > 0 { resetCache() }
        return removed
    }

    /// Offline retrieval. Returns hydrated `SearchHit`s with `score` set to
    /// the sparse query-document dot product.
    public func search(query: String, topK: Int, sourceContains: String? = nil) throws -> [SearchHit] {
        guard topK > 0 else { return [] }
        let queryVector = try model.encodeQuery(query)
        guard queryVector.count > 0 else { return [] }

        let docs = try loadDocuments(sourceContains: sourceContains)
        guard !docs.isEmpty else { return [] }

        var scored: [(Int64, Double)] = []
        scored.reserveCapacity(docs.count)
        for doc in docs {
            let score = ShimmerSparseVector.dot(queryVector.indices, queryVector.values,
                                                doc.indices, doc.values)
            if score > 0 {
                scored.append((doc.rowID, Double(score)))
            }
        }
        guard !scored.isEmpty else { return [] }
        scored.sort {
            if $0.1 == $1.1 { return $0.0 < $1.0 }
            return $0.1 > $1.1
        }
        return try hydrate(Array(scored.prefix(topK)))
    }

    // MARK: - Storage

    private func createTable() throws {
        try db.execute(
            """
            CREATE TABLE IF NOT EXISTS \(Self.tableName) (
                rowid INTEGER PRIMARY KEY,
                model_id TEXT NOT NULL,
                indices BLOB NOT NULL,
                vec_values BLOB NOT NULL,
                dim INTEGER NOT NULL
            )
            """)
        try db.execute(
            "CREATE INDEX IF NOT EXISTS idx_shimmer_model ON \(Self.tableName)(model_id)")
    }

    private static func makeModelID(modelDirectory: URL, maxLength: Int) -> String {
        "\(modelDirectory.standardizedFileURL.path)|\(maxLength)|v1"
    }

    private func insertVector(rowID: Int64, vector: ShimmerSparseVector) throws {
        try db.execute(
            """
            INSERT OR REPLACE INTO \(Self.tableName)
            (rowid, model_id, indices, vec_values, dim) VALUES (?, ?, ?, ?, ?)
            """,
            [.int(rowID), .text(modelID), .blob(Self.encodeInt64(vector.indices)),
             .blob(Self.encodeFloat(vector.values)),
             .int(Int64(ShimmerSparseEmbedding.dimension))])
    }

    private func resetCache() {
        lock.lock()
        cachedDocs = nil
        cachedModelID = nil
        lock.unlock()
    }

    private static func matches(_ source: String, filter: String?) -> Bool {
        guard let filter, !filter.isEmpty else { return true }
        return source.contains(filter)
    }

    /// Always loads the full model index and filters in memory, so the cache
    /// is valid for every `sourceContains` value.
    private func loadDocuments(sourceContains: String?) throws -> [IndexedDoc] {
        lock.lock()
        if let cachedDocs, cachedModelID == modelID {
            lock.unlock()
            return cachedDocs.filter { Self.matches($0.source, filter: sourceContains) }
        }
        lock.unlock()

        let rows = try db.query(
            """
            SELECT v.rowid, v.indices, v.vec_values, c.source
            FROM \(Self.tableName) v JOIN chunks c ON c.rowid = v.rowid
            WHERE v.model_id = ?
            """,
            [.text(modelID)])
        let docs = rows.compactMap { row -> IndexedDoc? in
            guard let rowID = row["rowid"]?.intValue,
                  let source = row["source"]?.stringValue,
                  let indexData = row["indices"]?.dataValue,
                  let valueData = row["vec_values"]?.dataValue else { return nil }
            return IndexedDoc(rowID: rowID,
                              source: source,
                              indices: Self.decodeInt64(indexData),
                              values: Self.decodeFloat(valueData))
        }

        if docs.count <= Self.maxCachedDocs {
            lock.lock()
            cachedDocs = docs
            cachedModelID = modelID
            lock.unlock()
        }
        return docs.filter { Self.matches($0.source, filter: sourceContains) }
    }

    private func hydrate(_ candidates: [(Int64, Double)]) throws -> [SearchHit] {
        guard !candidates.isEmpty else { return [] }
        var byID: [Int64: SearchHit] = [:]
        for start in stride(from: 0, to: candidates.count, by: Self.hydrateBatchSize) {
            let batch = Array(candidates[start..<min(start + Self.hydrateBatchSize, candidates.count)])
            let placeholders = Array(repeating: "?", count: batch.count).joined(separator: ",")
            let rows = try db.query(
                """
                SELECT rowid, text, source, chunk_index, heading FROM chunks
                WHERE rowid IN (\(placeholders))
                """,
                batch.map { .int($0.0) })
            for row in rows {
                guard let rowID = row["rowid"]?.intValue,
                      let text = row["text"]?.stringValue,
                      let source = row["source"]?.stringValue else { continue }
                byID[rowID] = SearchHit(
                    rowID: rowID,
                    text: text,
                    source: source,
                    chunkIndex: Int(row["chunk_index"]?.intValue ?? 0),
                    heading: row["heading"]?.stringValue ?? "",
                    score: 0,
                    vectorScore: nil,
                    ftsScore: nil,
                    rrfScore: nil,
                    binaryScore: nil)
            }
        }
        return candidates.compactMap { rowID, score in
            guard var hit = byID[rowID] else { return nil }
            hit.score = score
            return hit
        }
    }

    private static func encodeInt64(_ values: [Int64]) -> Data {
        var data = Data()
        data.reserveCapacity(values.count * MemoryLayout<Int64>.stride)
        for value in values {
            var little = value.littleEndian
            withUnsafeBytes(of: &little) { data.append(contentsOf: $0) }
        }
        return data
    }

    private static func decodeInt64(_ data: Data) -> [Int64] {
        let count = data.count / MemoryLayout<Int64>.stride
        var result = [Int64](repeating: 0, count: count)
        result.withUnsafeMutableBytes { output in
            data.withUnsafeBytes { input in
                guard let base = output.baseAddress, let source = input.baseAddress else { return }
                memcpy(base, source, min(input.count, count * MemoryLayout<Int64>.stride))
            }
        }
        return result.map(\.littleEndian)
    }

    private static func encodeFloat(_ values: [Float]) -> Data {
        var data = Data()
        data.reserveCapacity(values.count * MemoryLayout<Float>.stride)
        for value in values {
            var little = value.bitPattern.littleEndian
            withUnsafeBytes(of: &little) { data.append(contentsOf: $0) }
        }
        return data
    }

    private static func decodeFloat(_ data: Data) -> [Float] {
        let count = data.count / MemoryLayout<Float>.stride
        var bits = [UInt32](repeating: 0, count: count)
        bits.withUnsafeMutableBytes { output in
            data.withUnsafeBytes { input in
                guard let base = output.baseAddress, let source = input.baseAddress else { return }
                memcpy(base, source, min(input.count, count * MemoryLayout<UInt32>.stride))
            }
        }
        return bits.map { Float(bitPattern: $0.littleEndian) }
    }
}
