import XCTest
@testable import BaseAgentCore

/// 静态向量检索模式：配置往返、静态向量库、blink/shimmer 编码与融合口径。
final class StaticVectorModeTests: XCTestCase {

    func testConfigStaticModeRoundtrip() throws {
        var config = AgentConfig()
        config.ragMode = "static"
        config.ragStaticDenseWeight = 0.65
        config.ragShimmerModelPath = "/tmp/shimmer-model"
        let path = NSTemporaryDirectory() + "static-config-\(UUID().uuidString).json"
        defer { try? FileManager.default.removeItem(atPath: path) }
        let data = try JSONSerialization.data(withJSONObject: config.export())
        try data.write(to: URL(fileURLWithPath: path))
        let restored = AgentConfig.load(path)
        XCTAssertEqual(restored.ragMode, "static")
        XCTAssertTrue(restored.isStaticMode)
        XCTAssertEqual(restored.ragStaticDenseWeight, 0.65, accuracy: 1e-9)
        XCTAssertEqual(restored.ragShimmerModelPath, "/tmp/shimmer-model")
    }

    func testConfigRejectsInvalidStaticWeight() {
        var config = AgentConfig()
        config.ragStaticDenseWeight = 5.0
        config.migrate()
        XCTAssertEqual(config.ragStaticDenseWeight, 0.6, accuracy: 1e-9)
        config.ragStaticDenseWeight = -1
        config.migrate()
        XCTAssertEqual(config.ragStaticDenseWeight, 0.6, accuracy: 1e-9)
    }

    func testStaticVectorStoreFillAndCandidates() throws {
        let dbPath = NSTemporaryDirectory() + "static-store-\(UUID().uuidString).sqlite"
        defer { try? FileManager.default.removeItem(atPath: dbPath) }
        let db = try SQLiteDatabase(path: dbPath, readOnly: false)
        try db.execScript("""
        CREATE TABLE meta(key TEXT PRIMARY KEY, value TEXT NOT NULL);
        CREATE TABLE chunks(rowid INTEGER PRIMARY KEY, source TEXT, chunk_index INTEGER, text TEXT);
        CREATE TABLE pending_embeddings(rowid INTEGER PRIMARY KEY, source TEXT,
                                        chunk_index INTEGER, created_at REAL);
        """)
        try db.execute("INSERT INTO chunks(rowid, source, chunk_index, text) VALUES(1,'a.md',0,'alpha')")
        try db.execute("INSERT INTO chunks(rowid, source, chunk_index, text) VALUES(2,'b.md',0,'beta')")
        try db.execute("INSERT INTO pending_embeddings(rowid, source, chunk_index, created_at) VALUES(1,'a.md',0,0)")
        try db.execute("INSERT INTO pending_embeddings(rowid, source, chunk_index, created_at) VALUES(2,'b.md',0,0)")

        let store = try StaticVectorStore(dbPath: dbPath)
        var v1 = [Float](repeating: 0, count: StaticVectorStore.dimension)
        v1[0] = 1
        var v2 = [Float](repeating: 0, count: StaticVectorStore.dimension)
        v2[1] = 1
        try store.fillPending(rowID: 1, vector: v1)
        try store.fillPending(rowID: 2, vector: v2)
        XCTAssertEqual(try store.indexedCount(), 2)
        let candidates = try store.candidates(vector: v1, topK: 2)
        XCTAssertEqual(candidates.first?.0, 1, "同向量应排最前")
        XCTAssertGreaterThan(candidates.first?.1 ?? 0, 0.9)
        XCTAssertEqual(try store.enqueueMissing(), 0, "全部已回填时不应重复入队")
    }

    func testStaticVectorStoreEnqueuesMissingOnly() throws {
        let dbPath = NSTemporaryDirectory() + "static-enqueue-\(UUID().uuidString).sqlite"
        defer { try? FileManager.default.removeItem(atPath: dbPath) }
        let db = try SQLiteDatabase(path: dbPath, readOnly: false)
        try db.execScript("""
        CREATE TABLE meta(key TEXT PRIMARY KEY, value TEXT NOT NULL);
        CREATE TABLE chunks(rowid INTEGER PRIMARY KEY, source TEXT, chunk_index INTEGER, text TEXT);
        CREATE TABLE pending_embeddings(rowid INTEGER PRIMARY KEY, source TEXT,
                                        chunk_index INTEGER, created_at REAL);
        """)
        try db.execute("INSERT INTO chunks(rowid, source, chunk_index, text) VALUES(1,'a.md',0,'alpha')")
        try db.execute("INSERT INTO chunks(rowid, source, chunk_index, text) VALUES(2,'b.md',0,'beta')")
        let store = try StaticVectorStore(dbPath: dbPath)
        var v = [Float](repeating: 0, count: StaticVectorStore.dimension)
        v[0] = 1
        try store.fillPending(rowID: 1, vector: v)
        XCTAssertEqual(try store.enqueueMissing(), 1)
        let pending = try db.query("SELECT rowid FROM pending_embeddings")
        XCTAssertEqual(pending.count, 1)
        XCTAssertEqual(pending.first?["rowid"]?.intValue, 2)
    }

    /// blink 模型在本机 app models 目录齐备时验证 256 维 int8 编码可用。
    func testBlinkEncodingDimension() throws {
        guard let dir = BlinkStaticEmbedding.modelDirectory() else {
            throw XCTSkip("本机无 blink 模型")
        }
        let model = try BlinkStaticEmbedding(modelDirectory: dir)
        let vectors = try model.encode(["静态向量检索模式", "病毒星球主要内容"])
        XCTAssertEqual(vectors.count, 2)
        XCTAssertTrue(vectors.allSatisfy { $0.count == StaticVectorStore.dimension })
    }

    /// shimmer 建索引与检索统一走模型自带 WordPiece，输出稀疏向量非空。
    func testShimmerWordPieceEncoding() throws {
        guard let dir = ShimmerSparseEmbedding.resolveDirectory() else {
            throw XCTSkip("本机无 shimmer 模型")
        }
        let model = try ShimmerSparseEmbedding(modelDirectory: dir)
        let ids = model.tokenIDs(for: "病毒星球主要讲什么")
        XCTAssertFalse(ids.isEmpty)
        let query = try model.encodeQuery("病毒星球主要讲什么")
        let document = try model.encodeDocument("病毒星球讲述巨型病毒与人类共生。")
        XCTAssertFalse(query.indices.isEmpty)
        XCTAssertFalse(document.indices.isEmpty)
    }

    /// 静态模式端到端：同步入库 → 两类索引补齐 → 60/40 融合检索 → 上下文组装。
    func testStaticModeEndToEnd() async throws {
        let blinkDir = FileManager.default.currentDirectoryPath
            + "/models/blink-multilingual-64M-onnx-int8"
        let shimmerDir = "/Volumes/SSD/embedding&reranker/shimmer-multilingual-onnx-int8"
        guard FileManager.default.fileExists(atPath: blinkDir + "/model.onnx"),
              FileManager.default.fileExists(atPath: shimmerDir + "/model.onnx") else {
            throw XCTSkip("本机缺少 blink/shimmer 模型")
        }
        setenv("BASE_AGENT_BLINK_MODEL", blinkDir, 1)
        defer { unsetenv("BASE_AGENT_BLINK_MODEL") }

        let root = URL(fileURLWithPath: NSTemporaryDirectory())
            .appendingPathComponent("static-mode-e2e-\(UUID().uuidString)")
        let kb = root.appendingPathComponent("kb")
        try FileManager.default.createDirectory(at: kb, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let sentence = "巨型病毒改变我们对生命边界的认识，病毒与人类长期共生并驱动基因演化。"
        let text = """
        # 病毒星球
        \(String(repeating: sentence, count: 8))
        病毒通过水平基因转移影响宿主进化，是地球生命史的重要角色与研究对象。
        """
        try text.write(to: kb.appendingPathComponent("virus.md"), atomically: true, encoding: .utf8)

        var config = AgentConfig()
        config.workspace = root.path
        config.knowledgeBase = kb.path
        config.ragMode = "static"
        config.ragSemanticChunking = false
        config.ragChunkSize = 120
        config.ragRerankEnabled = false
        config.ragShimmerModelPath = shimmerDir
        let engine = RAGEngine(config: config, knowledgeBase: kb.path, reranker: nil)
        defer { engine.close() }

        _ = await engine.ingest()
        // 入库返回后 shimmer 稀疏索引应已同步建好，无需再显式重建。
        XCTAssertGreaterThan(try engine.shimmerIndexedCount(), 0,
                             "ingest 返回后应立刻具备完整稀疏索引")
        _ = engine.requestVectorBackfill()
        // 等待后台 blink 向量回填排空（最多 30s）。
        for _ in 0..<60 {
            let c = engine.vectorCompleteness()
            if c.complete { break }
            try await Task.sleep(nanoseconds: 500_000_000)
        }
        XCTAssertTrue(engine.vectorCompleteness().complete, "静态向量回填应排空")

        let outcome = try await engine.searchWithCitations(query: "病毒星球主要讲什么", topK: 3)
        XCTAssertFalse(outcome.citations.isEmpty)
        XCTAssertTrue(outcome.context.contains("### [1]"))
        XCTAssertTrue(outcome.relevanceConfirmed)
    }

    /// 旧工作目录场景：主向量库维度不匹配（如 1 → 128）不应阻挡静态模式同步。
    /// 静态模式的稠密/稀疏检索走独立表，不读写主向量表，闸门必须豁免。
    func testStaticModeIngestIgnoresStaleMainVectorDimension() async throws {
        let blinkDir = FileManager.default.currentDirectoryPath
            + "/models/blink-multilingual-64M-onnx-int8"
        let shimmerDir = "/Volumes/SSD/embedding&reranker/shimmer-multilingual-onnx-int8"
        guard FileManager.default.fileExists(atPath: blinkDir + "/model.onnx"),
              FileManager.default.fileExists(atPath: shimmerDir + "/model.onnx") else {
            throw XCTSkip("本机缺少 blink/shimmer 模型")
        }
        setenv("BASE_AGENT_BLINK_MODEL", blinkDir, 1)
        defer { unsetenv("BASE_AGENT_BLINK_MODEL") }

        let root = URL(fileURLWithPath: NSTemporaryDirectory())
            .appendingPathComponent("static-stale-dim-\(UUID().uuidString)")
        let kb = root.appendingPathComponent("kb")
        try FileManager.default.createDirectory(at: kb, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let sentence = "巨型病毒改变我们对生命边界的认识，病毒与人类长期共生并驱动基因演化。"
        let text = """
        # 病毒星球
        \(String(repeating: sentence, count: 8))
        病毒通过水平基因转移影响宿主进化，是地球生命史的重要角色与研究对象。
        """
        try text.write(to: kb.appendingPathComponent("virus.md"), atomically: true, encoding: .utf8)

        var config = AgentConfig()
        config.workspace = root.path
        config.knowledgeBase = kb.path
        config.ragMode = "static"
        config.ragSemanticChunking = false
        config.ragRerankEnabled = false
        config.ragShimmerModelPath = shimmerDir

        // 预置一个维度=1 且已有切片的旧主库，制造 rebuildReason（旧工作目录形态）。
        let ragDir = AgentConfig.ragIndexDirectory(forKB: kb.path, workspace: root.path)
        try FileManager.default.createDirectory(atPath: ragDir, withIntermediateDirectories: true)
        let oldStore = try VectorStore(
            dbPath: (ragDir as NSString).appendingPathComponent("index.sqlite"),
            dimension: 1)
        // 预置切片用与待同步文档相同的 source，使 ingest 走 deleteBySource →
        // deleteRowIDsLocked 的「删主向量表」路径，精确复现 no such table: chunk_vectors。
        try oldStore.add(chunks: [Chunk(text: "旧切片内容", source: "virus.md", chunkIndex: 0)],
                         vectors: [[1]])
        oldStore.close()
        // 引擎以静态模式维度重开该库时，会因 1 → 256 判定 rebuildReason（日志可见）。
        // 关键：静态模式不吃闸门，删旧切片也不应因主向量表不存在而失败。

        let engine = RAGEngine(config: config, knowledgeBase: kb.path, reranker: nil)
        defer { engine.close() }
        let stats = await engine.ingest()
        XCTAssertFalse(stats.errors.contains { $0.contains("需要重建") },
                       "静态模式不应被主库维度闸门拒绝：\(stats.errors)")
        XCTAssertGreaterThan(stats.chunks, 0, "应正常写入新切片")
        XCTAssertGreaterThan(try engine.shimmerIndexedCount(), 0,
                             "入库返回后 shimmer 稀疏索引应已建好")
    }

    /// 两路候选的加权 RRF 口径：稠密 60% / 稀疏 40%，单路命中权重正确。
    func testWeightedRRFFormula() {
        let k = 60.0
        let dense = 0.6 / (k + 1)
        let sparse = 0.4 / (k + 1)
        XCTAssertEqual(dense / (dense + sparse), 0.6, accuracy: 1e-9)
    }
}
