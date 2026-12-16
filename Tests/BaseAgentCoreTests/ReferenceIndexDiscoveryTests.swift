import XCTest
@testable import BaseAgentCore

/// 自动发现 / 导入已有索引分区的回归：只认完整分区，且导入后检索与本机源目录路径无关。
final class ReferenceIndexDiscoveryTests: XCTestCase {
    private final class FakeEmbedding: EmbeddingProvider {
        let identifier = "ref-fake"
        let dimension = 3
        func embedDocuments(_ texts: [String]) async throws -> [[Float]] {
            texts.map { text in
                var v = [Float](repeating: 0.01, count: dimension)
                for scalar in text.unicodeScalars {
                    v[Int(scalar.value) % dimension] += 1
                }
                return VectorCodec.normalize(v)
            }
        }
        func embedQuery(_ text: String) async throws -> [Float] {
            try await embedDocuments([text])[0]
        }
    }

    private func makeRoot() throws -> URL {
        let root = URL(fileURLWithPath: NSTemporaryDirectory())
            .appendingPathComponent("ref-index-\(UUID().uuidString)")
        try FileManager.default.createDirectory(
            at: root.appendingPathComponent("rag_data"), withIntermediateDirectories: true)
        return root
    }

    private func makeConfig(workspace: String, kb: String) -> AgentConfig {
        var config = AgentConfig()
        config.workspace = workspace
        config.knowledgeBase = kb
        config.ragRerankEnabled = false
        config.ragSemanticChunking = false
        config.ragChunkSize = 120
        config.ragChunkOverlap = 0
        return config
    }

    private func makePartition(_ dir: URL, fingerprint: String, withChunk: Bool) throws {
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let store = try VectorStore(dbPath: dir.appendingPathComponent("index.sqlite").path,
                                    dimension: 3, enableSQLiteVec: true,
                                    indexFingerprint: fingerprint)
        if withChunk {
            try store.add(chunks: [
                Chunk(text: "从其它电脑拷贝来的参考索引正文", source: "old.md", chunkIndex: 0),
            ], vectors: [[1, 0, 0]])
        }
        store.close()
    }

    func testDiscoveryAcceptsOnlyCompletePartitions() throws {
        let root = try makeRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let ragData = root.appendingPathComponent("rag_data")

        let good = ragData.appendingPathComponent("copied-good-1234abcd")
        try makePartition(good, fingerprint: "ref-fp", withChunk: true)
        try Data("{}".utf8).write(to: good.appendingPathComponent("manifest.json"))

        // 有 manifest 但没有 index.sqlite。
        let noIndex = ragData.appendingPathComponent("no-index-aaaaaaaa")
        try FileManager.default.createDirectory(at: noIndex, withIntermediateDirectories: true)
        try Data("{}".utf8).write(to: noIndex.appendingPathComponent("manifest.json"))

        // 有库和 manifest，但库里没有任何切片。
        let empty = ragData.appendingPathComponent("empty-bbbbbbbb")
        try makePartition(empty, fingerprint: "ref-fp", withChunk: false)
        try Data("{}".utf8).write(to: empty.appendingPathComponent("manifest.json"))

        // 有完整索引但没有 manifest（无法确认来源/分片归属）。
        let noManifest = ragData.appendingPathComponent("no-manifest-cccccccc")
        try makePartition(noManifest, fingerprint: "ref-fp", withChunk: true)

        let found = ReferenceIndexDiscovery.scan(workspace: root.path, excluding: [])
        XCTAssertEqual(found.count, 1, "只应导入完整的索引分区")
        XCTAssertEqual(found.first?.id, "ref:copied-good-1234abcd")
        XCTAssertEqual(found.first?.name, "copied-good-1234abcd")
        XCTAssertEqual(found.first?.chunkCount, 1)
        XCTAssertFalse(found.first?.isColbert ?? true)

        // 应用自己正在使用的分区必须被排除，避免重复挂载。
        XCTAssertTrue(ReferenceIndexDiscovery.scan(workspace: root.path,
                                                    excluding: [good.path]).isEmpty)
    }

    /// 拷机场景：索引目录名里的旧路径哈希在新机器上不成立，
    /// 用 ragDirOverride 直接绑定文件夹后仍能检索，且不会去读源目录。
    func testImportedPartitionSearchDoesNotDependOnSourcePath() async throws {
        let root = try makeRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let source = root.appendingPathComponent("old-machine-source")
        try FileManager.default.createDirectory(at: source, withIntermediateDirectories: true)
        let repetitive = String(repeating: "从其它机器同步来的参考资料：合同法违约责任条款。", count: 12)
        try repetitive.write(to: source.appendingPathComponent("law.md"),
                             atomically: true, encoding: .utf8)
        let copied = root.appendingPathComponent("rag_data").appendingPathComponent("copied-index-9999abcd")

        let config = makeConfig(workspace: root.path, kb: source.path)
        let embedding = FakeEmbedding()
        do {
            let writer = RAGEngine(config: config, knowledgeBase: source.path,
                                   embedding: embedding, reranker: nil,
                                   ragDirOverride: copied.path)
            let stats = await writer.ingest()
            XCTAssertGreaterThan(stats.chunks, 0)
            writer.close()
        }
        XCTAssertTrue(FileManager.default.fileExists(
            atPath: copied.appendingPathComponent("manifest.json").path))

        let found = ReferenceIndexDiscovery.scan(workspace: root.path, excluding: [])
        XCTAssertEqual(found.count, 1)
        XCTAssertEqual(found.first?.ragDir, copied.path)

        // 故意让 knowledgeBase 指向不存在的路径，检索只能来自导入的索引目录。
        let bogusSource = "/definitely/not/existing/source-directory"
        let reader = RAGEngine(config: config, knowledgeBase: bogusSource,
                               embedding: embedding, reranker: nil,
                               ragDirOverride: found[0].ragDir)
        defer { reader.close() }
        XCTAssertEqual(reader.ragDir, copied.path)
        XCTAssertTrue(reader.isReferenceIndex)
        let outcome = try await reader.searchWithCitations(query: "合同法违约责任", topK: 3)
        XCTAssertFalse(outcome.citations.isEmpty, "参考索引应可直接检索")

        let registry = ReferenceIndexRegistry()
        registry.replace(with: [ReferenceIndexRegistry.Entry(
            zone: KnowledgeZone(id: found[0].id, name: found[0].name,
                                source: found[0].ragDir),
            engine: reader)])
        XCTAssertEqual(registry.zones().map(\.id), ["ref:copied-index-9999abcd"])
        XCTAssertNotNil(registry.engine(for: "ref:copied-index-9999abcd"))
    }

    /// 通过 Agent 的 rag_tools(op="search") 实际使用的 multiZoneSearch 路径命中参考分区。
    func testAgentMultiZoneSearchFindsReferencePartition() async throws {
        let root = try makeRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let source = root.appendingPathComponent("old-machine-source")
        try FileManager.default.createDirectory(at: source, withIntermediateDirectories: true)
        try String(repeating: "合同法违约责任条款与赔偿损失的详细规定。", count: 10)
            .write(to: source.appendingPathComponent("law.md"),
                   atomically: true, encoding: .utf8)
        let copied = root.appendingPathComponent("rag_data")
            .appendingPathComponent("copied-index-9999abcd")

        let config = makeConfig(workspace: root.path, kb: source.path)
        let embedding = FakeEmbedding()
        let reference = RAGEngine(config: config, knowledgeBase: source.path,
                                  embedding: embedding, reranker: nil,
                                  ragDirOverride: copied.path)
        let stats = await reference.ingest()
        XCTAssertGreaterThan(stats.chunks, 0)

        var agentConfig = config
        agentConfig.knowledgeZones = [
            KnowledgeZone(id: "law", name: "法律", source: source.path,
                          enabled: true, isDefault: true),
        ]
        let agent = Agent(llm: UnloadedLLMService(), config: agentConfig,
                          callbacks: NoopCallbacks())
        agent.referenceRegistry.replace(with: [ReferenceIndexRegistry.Entry(
            zone: KnowledgeZone(id: "ref:copied-index-9999abcd",
                                name: "copied-index-9999abcd", source: copied.path),
            engine: reference)])
        defer { agent.close() }

        // 按参考分区文件夹名定向：结果 id 必须带 ref: 分区前缀，不与用户分区混淆。
        let outcome = try await agent.multiZoneSearch(query: "合同法违约责任",
                                                      topK: 6,
                                                      source: "copied-index-9999abcd")
        XCTAssertFalse(outcome.citations.isEmpty)
        XCTAssertTrue(outcome.citations.allSatisfy {
            $0.id.hasPrefix("ref:copied-index-9999abcd|")
        }, "参考分区结果应以 ref: 前缀归因：\(outcome.citations.map(\.id))")
    }

    /// 导入参考分区不得写进用户配置，也不得占用/替换已配置分区的引擎与同步路径。
    func testReferenceImportLeavesConfigAndUserZonesUntouched() async throws {
        let root = try makeRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let source = root.appendingPathComponent("old-machine-source")
        try FileManager.default.createDirectory(at: source, withIntermediateDirectories: true)
        try String(repeating: "合同法违约责任条款与赔偿损失的详细规定。", count: 10)
            .write(to: source.appendingPathComponent("law.md"),
                   atomically: true, encoding: .utf8)
        let copied = root.appendingPathComponent("rag_data")
            .appendingPathComponent("copied-index-9999abcd")

        var config = makeConfig(workspace: root.path, kb: source.path)
        config.knowledgeZones = [
            KnowledgeZone(id: "law", name: "法律", source: source.path,
                          enabled: true, isDefault: true),
        ]
        let configSnapshot = config.export()
        let agent = Agent(llm: UnloadedLLMService(), config: config,
                          callbacks: NoopCallbacks())
        defer { agent.close() }

        // 先在拷贝目录里造出一个参考分区，再注入注册表（模拟 App 的自动发现）。
        let reference = RAGEngine(config: config, knowledgeBase: source.path,
                                  embedding: FakeEmbedding(), reranker: nil,
                                  ragDirOverride: copied.path)
        let refStats = await reference.ingest()
        XCTAssertGreaterThan(refStats.chunks, 0)
        let found = ReferenceIndexDiscovery.scan(workspace: root.path,
                                                 excluding: [agent.ragEngine.ragDir])
        XCTAssertEqual(found.count, 1)
        agent.referenceRegistry.replace(with: [ReferenceIndexRegistry.Entry(
            zone: KnowledgeZone(id: found[0].id, name: found[0].name,
                                source: found[0].ragDir),
            engine: reference)])

        // 配置完全没变：参考分区不进 knowledgeZones / knowledgeBase。
        XCTAssertEqual(NSDictionary(dictionary: config.export()),
                       NSDictionary(dictionary: configSnapshot))
        XCTAssertEqual(config.knowledgeZones.map(\.id), ["law"])
        XCTAssertFalse(config.knowledgeZones.contains { $0.id.hasPrefix("ref:") })
        XCTAssertEqual(config.knowledgeBase, source.path)

        // 用户分区引擎表也没变，参考分区不在其中。
        XCTAssertEqual(Set(agent.zoneEngines.keys), ["law"])
        XCTAssertNil(agent.zoneEngines[found[0].id])

        // 用户分区照常同步与检索；定向到「法律」不应混入参考分区结果。
        let userStats = await agent.zoneEngines["law"]!.ingest()
        XCTAssertGreaterThan(userStats.chunks, 0)
        let scoped = try await agent.multiZoneSearch(query: "合同法违约责任",
                                                     topK: 6, source: "法律")
        XCTAssertFalse(scoped.citations.isEmpty)
        XCTAssertTrue(scoped.citations.allSatisfy { $0.id.hasPrefix("law|") },
                      "用户分区检索不应被参考分区污染：\(scoped.citations.map(\.id))")
    }

    private final class NoopCallbacks: AgentCallbacks {}
}
