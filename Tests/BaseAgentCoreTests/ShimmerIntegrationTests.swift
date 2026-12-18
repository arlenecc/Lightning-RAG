import XCTest
import Foundation
@testable import BaseAgentCore

final class ShimmerIntegrationTests: XCTestCase {
    private static let modelDir = "/Volumes/SSD/shimmer-multilingual/onnx-int8"

    func testConfigKeysRoundTrip() throws {
        XCTAssertFalse(AgentConfig().ragShimmerEnabled)
        XCTAssertEqual(AgentConfig().ragShimmerModelPath, "")

        let fm = FileManager.default
        let dir = URL(fileURLWithPath: NSTemporaryDirectory())
            .appendingPathComponent("shimmer-config-\(UUID().uuidString)", isDirectory: true)
        try fm.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: dir) }
        let path = dir.appendingPathComponent("config.json").path
        try """
        {"rag_shimmer_enabled": true, "rag_shimmer_model_path": "/tmp/shimmer-model"}
        """.write(toFile: path, atomically: true, encoding: .utf8)

        let config = AgentConfig.load(path)
        XCTAssertTrue(config.ragShimmerEnabled)
        XCTAssertEqual(config.ragShimmerModelPath, "/tmp/shimmer-model")
        let exported = config.export()
        XCTAssertEqual(exported["rag_shimmer_enabled"] as? Bool, true)
        XCTAssertEqual(exported["rag_shimmer_model_path"] as? String, "/tmp/shimmer-model")
    }

    func testModelLoadTokenizeAndEncode() throws {
        guard FileManager.default.fileExists(
            atPath: "\(Self.modelDir)/model.onnx") else {
            throw XCTSkip("shimmer ONNX 模型不存在")
        }
        let model = try ShimmerSparseEmbedding(modelDirectory: URL(fileURLWithPath: Self.modelDir))
        XCTAssertEqual(model.tokenIDs(for: "机器学习 信息检索"),
                       [222162, 220396, 220154, 233512])

        let query = try model.encodeQuery("机器学习 信息检索")
        let document = try model.encodeDocument("信息检索是机器学习在大规模文本中的应用。")
        XCTAssertFalse(query.indices.isEmpty)
        XCTAssertFalse(document.indices.isEmpty)
        XCTAssertGreaterThan(query.dot(document), 0)
    }

    func testSparseIndexBuildAndSearch() throws {
        guard FileManager.default.fileExists(
            atPath: "\(Self.modelDir)/model.onnx") else {
            throw XCTSkip("shimmer ONNX 模型不存在")
        }
        let fm = FileManager.default
        let dir = URL(fileURLWithPath: NSTemporaryDirectory())
            .appendingPathComponent("shimmer-index-\(UUID().uuidString)", isDirectory: true)
        try fm.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: dir) }
        let dbPath = dir.appendingPathComponent("index.sqlite").path
        let db = try SQLiteDatabase(path: dbPath)
        try db.execute("""
            CREATE TABLE chunks (
                rowid INTEGER PRIMARY KEY AUTOINCREMENT,
                id TEXT NOT NULL UNIQUE,
                source TEXT NOT NULL,
                source_hash TEXT NOT NULL,
                chunk_index INTEGER NOT NULL,
                text TEXT NOT NULL,
                heading TEXT NOT NULL DEFAULT '',
                metadata TEXT NOT NULL DEFAULT '{}',
                created_at REAL NOT NULL
            )
            """)
        let docs = [
            ("vienna.md", "5、维也纳：门牌号码能够透露哪些权力信息？玛丽亚·特蕾莎时期的门牌制度。"),
            ("box.md", "集装箱运输提高了物流效率，也改变了全球供应链。"),
            ("other.md", "今天的天气很好，适合外出散步。"),
        ]
        for (index, item) in docs.enumerated() {
            try db.execute("""
                INSERT INTO chunks(id, source, source_hash, chunk_index, text, heading, created_at)
                VALUES (?, ?, ?, ?, ?, '', 0)
                """, [.text("doc-\(index)"), .text(item.0), .text("h\(index)"),
                       .int(Int64(index)), .text(item.1)])
        }

        let retriever = try ShimmerSparseRetriever(
            modelDirectory: URL(fileURLWithPath: Self.modelDir), indexPath: dbPath)
        XCTAssertEqual(try retriever.indexedCount(), 0)
        XCTAssertEqual(try retriever.rebuildIndex(), docs.count)
        XCTAssertEqual(try retriever.indexedCount(), docs.count)

        let hits = try retriever.search(query: "维也纳的门牌号码能透露哪些权力信息？", topK: 2)
        XCTAssertFalse(hits.isEmpty)
        XCTAssertEqual(hits.first?.source, "vienna.md")
        XCTAssertGreaterThan(hits.first?.score ?? 0, 0)

        // 缓存已在上面的无过滤查询中预热；来源过滤必须在打分前生效，
        // 不能被全局 TopK 先截掉目标来源。
        let scoped = try retriever.search(query: "维也纳门牌号码 天气",
                                          topK: 1, sourceContains: "other.md")
        XCTAssertEqual(scoped.first?.source, "other.md")
    }
}
