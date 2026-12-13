import XCTest
@testable import BaseAgentCore

/// 多知识分库 wiki 端到端生命周期实测：
/// 两分区同步 → 摘要 → draft 聚合构建（全部落默认库）→ multiZoneSearch
/// 双轨检索（默认库词条轨 + 各分区原文轨）→ 命中热点跨库记账 → 热点优先
/// pass 跨库过滤 → mark 回写各分区库。
final class MultiZoneWikiE2E: XCTestCase {

    private final class NoopCallbacks: AgentCallbacks {}

    /// 固定输出一个足够长的词条页（避免空壳拒写）。
    private final class ScriptedWikiLLM: LLMService, @unchecked Sendable {
        let identifier = "mz-wiki-scripted"
        func chatStream(messages: [ChatMessage], tools: [JSONValue],
                        temperature: Double) -> AsyncThrowingStream<LLMStreamEvent, Error> {
            AsyncThrowingStream { c in
                c.yield(LLMStreamEvent(kind: .content, content: """
                =====PAGE: physics-topic=====
                ---
                name: physics-topic
                title: 物理词条
                description: 量子退火与组合优化的核心词条
                tags: [物理]
                sources: ["/docs/quantum.pdf"]
                ---
                量子退火利用量子隧穿效应求解组合优化问题，在旅行商与调度问题上
                有明确的应用记录。本词条覆盖算法原理、适用场景与已知实验数值，
                正文足够长以满足词条质量护栏对实质事实句的要求，供检索命中考查。
                """))
                c.yield(LLMStreamEvent(kind: .done))
                c.finish()
            }
        }
    }

    func testTwoZoneWikiLifecycle() async throws {
        let root = URL(fileURLWithPath: NSTemporaryDirectory())
            .appendingPathComponent("mz-wiki-e2e-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let physicsDir = root.appendingPathComponent("physics")
        let lawDir = root.appendingPathComponent("law")
        try FileManager.default.createDirectory(at: physicsDir, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: lawDir, withIntermediateDirectories: true)
        try """
        # 量子退火原理

        量子退火是一种利用量子隧穿效应寻找目标函数全局基态的优化方法，
        由加拿大 D-Wave 系统公司于 2011 年推出首款商用量子退火机。

        ## 组合优化应用

        在组合优化领域，量子退火被用于求解旅行商问题、车辆路径规划与车间调度。
        实验记录显示，在特定稠密图实例上，退火 20 微秒即可收敛到近似基态，
        相比经典模拟退火在部分基准上取得更低能量解。D-Wave 2000Q 拥有
        2048 个量子比特，耦合结构为 Chimera 拓扑，可嵌入约 64 个城市规模
        的 TSP 实例。后续的 Advantage 机型扩展到 5000 余量子比特。
        """.write(to: physicsDir.appendingPathComponent("quantum.md"),
                  atomically: true, encoding: .utf8)
        try """
        # 合同违约责任

        当事人一方不履行合同义务或者履行合同义务不符合约定的，应当承担
        继续履行、采取补救措施或者赔偿损失等违约责任。

        ## 赔偿范围

        违约方应当赔偿守约方因此遭受的全部损失，包括合同履行后可以获得的
        利益，但不得超过违约方订立合同时预见到或者应当预见到的损失。
        当事人可以约定一方违约时应当根据违约情况向对方支付一定数额的
        违约金，也可以约定因违约产生的损失赔偿额的计算方法。约定的违约金
        低于造成的损失的，人民法院或者仲裁机构可以根据当事人的请求予以增加。
        """.write(to: lawDir.appendingPathComponent("contract.md"),
                  atomically: true, encoding: .utf8)

        var config = AgentConfig()
        config.workspace = root.path
        config.knowledgeBase = physicsDir.path
        config.ragMode = "wiki"
        config.ragChunkSize = 400
        config.knowledgeZones = [
            KnowledgeZone(id: "physics", name: "物理", source: physicsDir.path,
                          enabled: true, isDefault: true),
            KnowledgeZone(id: "law", name: "法律", source: lawDir.path, enabled: true),
        ]
        let agent = Agent(llm: UnloadedLLMService(), config: config,
                          callbacks: NoopCallbacks())
        defer { agent.close() }
        XCTAssertEqual(agent.zoneEngines.count, 2)
        XCTAssertTrue(agent.zoneEngines["physics"] === agent.ragEngine)

        // 1) 各分区独立同步（wiki 模式 FTS-only，无需 embedding）。
        for zone in config.knowledgeZones {
            let stats = await agent.zoneEngines[zone.id]!.ingest(log: { line in
                print("[ingest-\(zone.name)] \(line)")
            })
            XCTAssertEqual(stats.processed, 1, "\(zone.name) 应同步 1 文档")
            XCTAssertTrue(stats.errors.isEmpty, stats.errors.joined(separator: ";"))
        }

        // 2) 为两分区文档造全书摘要（draft 阶段输入）。
        for zone in config.knowledgeZones {
            let engine = agent.zoneEngines[zone.id]!
            let store = try VectorStore(dbPath: engine.indexDBPath,
                                        dimension: 2, enableSQLiteVec: false)
            defer { store.close() }
            let docName = zone.id == "physics" ? "quantum.md" : "contract.md"
            guard case .found(let rec) = engine.lookupDocument(docName) else {
                return XCTFail("\(zone.name) 文档应已入库")
            }
            try store.upsertBookSummary(BookSummaryRecord(
                docID: rec.docID, summary: "\(zone.name)分区的全书摘要内容。"))
        }

        // 3) draft 聚合构建：两分区摘要都进默认库。
        let fingerprint = agent.allZonesWikiSourceFingerprint()
        let draftStats = await agent.ragEngine.buildKnowledgeWiki(
            auxLLM: ScriptedWikiLLM(),
            extraDocOutlines: agent.allZonesWikiDocOutlines(),
            stage: .draft,
            extraDraftChunks: agent.allZonesWikiDraftChunks(),
            sourceFingerprint: fingerprint)
        XCTAssertEqual(draftStats.failedBatches, 0)
        XCTAssertGreaterThanOrEqual(draftStats.batches, 2,
                                    "两个分区的摘要应各成一批（按 source 聚合）")
        XCTAssertGreaterThanOrEqual(agent.ragEngine.wikiPageCount(), 1)
        XCTAssertEqual(agent.ragEngine.wikiBuildStage()?.stage, .draft)

        // 4) 多库联合检索：query 命中物理分区原文轨 + 默认库词条轨。
        let outcome = try await agent.multiZoneSearch(query: "量子退火", topK: 3)
        XCTAssertFalse(outcome.citations.isEmpty, "联合检索应有命中")
        // 词条在默认库：physics| 前缀的 citation 应包含词条轨或原文轨。
        let zonesHit = Set(outcome.citations.compactMap {
            $0.id.split(separator: "|").first.map(String.init)
        })
        XCTAssertTrue(zonesHit.contains("physics"),
                      "物理分区应命中，实际分区：\(zonesHit)")
        // 热点记账：默认库（词条轨）与物理分区（原文轨）都应有待提取热点。
        let pending = agent.allZonesPendingWikiHotSources()
        XCTAssertFalse(pending.isEmpty, "检索命中应产生跨库待提取热点")
        XCTAssertTrue(pending.contains { $0.contains("quantum") },
                      "命中的 quantum 文档应入热点：\(pending)")

        // 5) 热点优先 pass：只细化热点切片，跨库标记格式可被过滤命中。
        let hotLLM = HotCaptureLLMForMZ()
        let hotStats = await agent.ragEngine.buildKnowledgeWiki(
            auxLLM: hotLLM,
            extraChunkRefs: agent.allZonesKnowledgeGraphSourceChunks(),
            extraDocOutlines: agent.allZonesWikiDocOutlines(),
            stage: .refined,
            hotSources: pending, checkpointKey: "hot")
        XCTAssertGreaterThanOrEqual(hotStats.batches, 1, "热点切片应成批处理")
        let hotInput = hotLLM.captured.joined(separator: "\n")
        XCTAssertTrue(hotInput.contains("量子退火"), "热点 pass 应包含命中文档切片")
        XCTAssertFalse(hotInput.contains("合同违约"),
                       "未命中的法律分区切片不应进入热点 pass")

        // 6) mark 回写：热点清零。
        agent.markWikiHotExtracted(pending)
        XCTAssertTrue(agent.allZonesPendingWikiHotSources().isEmpty,
                      "处理过的热点应跨库标记完成")

        // 7) 全量 refined 收尾：阶段推进到 refined。
        _ = await agent.ragEngine.buildKnowledgeWiki(
            auxLLM: ScriptedWikiLLM(),
            extraChunkRefs: agent.allZonesKnowledgeGraphSourceChunks(),
            extraDocOutlines: agent.allZonesWikiDocOutlines(),
            stage: .refined, sourceFingerprint: fingerprint)
        XCTAssertEqual(agent.ragEngine.wikiBuildStage()?.stage, .refined)
    }
}

/// 捕获 user 输入用于断言热点过滤（多库 E2E 专用）。
private final class HotCaptureLLMForMZ: LLMService, @unchecked Sendable {
    let identifier = "mz-hot-capture"
    private let lock = NSLock()
    private(set) var captured: [String] = []
    func chatStream(messages: [ChatMessage], tools: [JSONValue],
                    temperature: Double) -> AsyncThrowingStream<LLMStreamEvent, Error> {
        let text = messages.map { $0.content }.joined(separator: "\n")
        lock.lock(); captured.append(text); lock.unlock()
        return AsyncThrowingStream { c in
            c.yield(LLMStreamEvent(kind: .content, content: """
            =====PAGE: hot-physics=====
            ---
            name: hot-physics
            title: 热点物理词条
            description: 热点优先细化产出
            tags: [物理]
            ---
            热点优先细化从命中的物理分区切片提取关键事实，包含量子退火的
            原理细节与实验数值，正文长度满足词条质量护栏要求。
            """))
            c.yield(LLMStreamEvent(kind: .done))
            c.finish()
        }
    }
}
