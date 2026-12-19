import XCTest
@testable import BaseAgentCore

final class MultiZoneTests: XCTestCase {
    func testLegacyConfigMigratesToSingleZone() throws {
        var config = AgentConfig()
        config.knowledgeBase = "/tmp/kb-legal"
        config.ragMode = "vector"
        config.migrate()
        XCTAssertEqual(config.knowledgeZones.count, 1)
        XCTAssertEqual(config.knowledgeZones.first?.source, "/tmp/kb-legal")
        XCTAssertTrue(config.knowledgeZones.first?.isDefault == true)
        XCTAssertFalse(config.knowledgeZones.first?.id.isEmpty ?? true)
    }

    func testMultipleZonesDefaultUniqueAndMounted() {
        var config = AgentConfig()
        config.knowledgeZones = [
            KnowledgeZone(id: "a", name: "法律", source: "/kb/a", enabled: true, isDefault: true),
            KnowledgeZone(id: "b", name: "医学", source: "/kb/b", enabled: true, isDefault: true),
            KnowledgeZone(id: "c", name: "关闭", source: "/kb/c", enabled: false),
        ]
        config.migrate()
        XCTAssertEqual(config.knowledgeZones.filter { $0.isDefault }.count, 1, "默认分区唯一")
        XCTAssertEqual(config.mountedZones.count, 2, "仅启用的分区挂载")
        XCTAssertEqual(config.defaultZone?.name, "法律")
    }

    func testRoundtripZonesViaExport() throws {
        var config = AgentConfig()
        config.knowledgeZones = [
            KnowledgeZone(id: "z1", name: "法律", source: "/kb/law", enabled: true, isDefault: true),
            KnowledgeZone(id: "z2", name: "医学", source: "/kb/med", enabled: false),
        ]
        let data = try JSONSerialization.data(withJSONObject: config.export())
        let path = NSTemporaryDirectory() + "mz-\(UUID().uuidString).json"
        try data.write(to: URL(fileURLWithPath: path))
        defer { try? FileManager.default.removeItem(atPath: path) }
        let restored = AgentConfig.load(path)
        XCTAssertEqual(restored.knowledgeZones.count, 2)
        XCTAssertEqual(restored.knowledgeZones.first?.name, "法律")
        XCTAssertEqual(restored.knowledgeZones.last?.enabled, false)
    }

    /// 不同分区 rowID 从 1 开始会碰撞，融合必须用 分区:id 复合键避免错误合并。
    func testFuseSeparatesSameRowIDAcrossZones() {
        let c1 = RAGCitation(id: "1", rank: 1, source: "a.md", text: "法律切片", score: 0.9)
        let c2 = RAGCitation(id: "1", rank: 1, source: "b.md", text: "医学切片", score: 0.8)
        let resultA = MultiZoneRetrieval.ZoneResult(zoneName: "法律", citations: [c1])
        let resultB = MultiZoneRetrieval.ZoneResult(zoneName: "医学", citations: [c2])
        let fused = MultiZoneRetrieval.fuse([resultA, resultB], topK: 10)
        XCTAssertEqual(fused.count, 2, "同 rowID 不同分区必须各自保留")
        XCTAssertTrue(fused.allSatisfy { $0.id.contains("|") }, "id 需含分区前缀")
        XCTAssertEqual(fused.filter { $0.text == "法律切片" }.count, 1)
        XCTAssertEqual(fused.filter { $0.text == "医学切片" }.count, 1)
    }

    /// 领域名相同但 id 不同的分区不得被融合误合并。
    func testFuseSeparatesSameNameDifferentID() {
        let c1 = RAGCitation(id: "1", rank: 1, source: "a.md", text: "A库切片")
        let c2 = RAGCitation(id: "1", rank: 1, source: "b.md", text: "B库切片")
        let rA = MultiZoneRetrieval.ZoneResult(zoneID: "id-a", zoneName: "同名", citations: [c1])
        let rB = MultiZoneRetrieval.ZoneResult(zoneID: "id-b", zoneName: "同名", citations: [c2])
        XCTAssertEqual(MultiZoneRetrieval.fuse([rA, rB], topK: 10).count, 2)
    }

    func testEmptySourceZoneSurvivesMigration() {
        var config = AgentConfig()
        config.workspace = "/tmp/ws"
        config.knowledgeZones = [
            KnowledgeZone(id: "z", name: "新库", source: "", enabled: true, isDefault: false),
        ]
        config.migrate()
        XCTAssertEqual(config.knowledgeZones.count, 1, "空 source 分区不得被丢弃")
        XCTAssertEqual(config.knowledgeZones.first?.source,
                       "/tmp/ws/knowledge_base", "空 source 补成默认目录")
    }

    func testDuplicateSourceZonesDeduped() {
        var config = AgentConfig()
        config.knowledgeZones = [
            KnowledgeZone(id: "a", name: "一", source: "/kb/same", isDefault: true),
            KnowledgeZone(id: "b", name: "二", source: "/kb/same"),
            KnowledgeZone(id: "c", name: "三", source: "/kb/other"),
        ]
        config.migrate()
        XCTAssertEqual(config.knowledgeZones.count, 2, "同源分区去重")
    }

    /// 融合后候选必须保留 zoneID + 库内 localID，供「按来源路由精排」使用。
    func testFuseCandidatesPreservesRoutingKeys() {
        let c1 = MultiZoneRetrieval.ZoneCandidate(
            zoneID: "law", zoneName: "法律", localID: "42",
            text: "相同正文", source: "a.md", heading: "", rrfScore: 0.01, baseScore: 0.5)
        let c2 = MultiZoneRetrieval.ZoneCandidate(
            zoneID: "med", zoneName: "医学", localID: "42",
            text: "相同正文", source: "b.md", heading: "", rrfScore: 0.01, baseScore: 0.6)
        let fused = MultiZoneRetrieval.fuseCandidates([
            .init(zoneID: "law", zoneName: "法律", candidates: [c1]),
            .init(zoneID: "med", zoneName: "医学", candidates: [c2]),
        ], topK: 10)
        XCTAssertEqual(fused.count, 2, "不同库同 localID 不得被误合并")
        XCTAssertTrue(fused.contains { $0.zoneID == "law" && $0.localID == "42" })
        XCTAssertTrue(fused.contains { $0.zoneID == "med" && $0.localID == "42" })
        XCTAssertTrue(fused.allSatisfy { $0.rrfScore > 0 }, "融合分须写入")
    }

    func testFuseAppliesZoneWeight() {
        let c = RAGCitation(id: "1", rank: 1, source: "a.md", text: "x")
        let heavy = MultiZoneRetrieval.ZoneResult(zoneName: "A", citations: [c], weight: 1)
        let light = MultiZoneRetrieval.ZoneResult(zoneName: "B", citations: [c], weight: 0.1)
        let fused = MultiZoneRetrieval.fuse([heavy, light], topK: 10)
        XCTAssertEqual(fused.count, 2)
        let a = fused.first { $0.id.hasPrefix("A|") }
        let b = fused.first { $0.id.hasPrefix("B|") }
        XCTAssertGreaterThan(a?.score ?? 0, (b?.score ?? 0) * 2, "权重高的分区得分显著更高")
    }

    /// top-1 原文直入上下文；其余分片合并后只给核心句，不再逐片判定二元相关。
    func testCompressedContextKeepsTop1AndCompressesRest() throws {
        let top1 = "合同法第一百零七条规定当事人一方不履行合同义务应当承担违约责任。"
        let filler = String(repeating: "这是与问题无关的补充说明文字。", count: 40)
        let citations = [
            RAGCitation(id: "law|1", rank: 1, source: "a.md", heading: "合同",
                        text: top1, score: 0.9, isPrimary: true),
            RAGCitation(id: "med|2", rank: 2, source: "b.md", heading: "诊疗",
                        text: filler + "临床诊断应当结合患者症状与检查结果。", score: 0.8),
        ]
        let context = try compressedRAGContext(citations)
        XCTAssertTrue(context.contains(top1), "top-1 必须原文进入上下文")
        XCTAssertTrue(context.contains("其余 1 条"), "需说明其余分片数量")
        XCTAssertTrue(context.contains("核心观点句"), "其余分片须走核心句压缩")
        XCTAssertFalse(context.contains(filler), "其余分片不得整段原文进入上下文")
    }

    func testCompressedContextSingleCitationIsVerbatim() throws {
        let text = "唯一命中切片的完整原文。"
        let citations = [RAGCitation(id: "law|1", rank: 1, source: "a.md", text: text, score: 0.7)]
        let context = try compressedRAGContext(citations)
        XCTAssertTrue(context.contains(text))
        XCTAssertFalse(context.contains("核心观点句"))
    }

    /// 目录类查询必须保留章节名+页码原文，不能被核心句提取压掉。
    func testCompressedContextKeepsOutlineVerbatim() throws {
        let outline = "# 第十二章解读波浪 …… 208\n诞生 …… 212 当海水遇到陆地 …… 224"
        let citations = [
            RAGCitation(id: "1", rank: 1, source: "水的密码.pdf", text: outline, score: 0.7),
            RAGCitation(id: "2", rank: 2, source: "水的密码.pdf",
                        text: "# 第十三章阿曼欣喜之旅 …… 244\n第十四章海岸 …… 260", score: 0.6),
        ]
        let context = try compressedRAGContext(citations, query: "水的密码 完整目录 所有章节")
        XCTAssertTrue(context.contains("第十二章解读波浪"), "目录原文必须保留")
        XCTAssertTrue(context.contains("第十三章阿曼欣喜之旅"))
        XCTAssertFalse(context.contains("核心观点句"), "目录不走核心句压缩")
    }

    /// source 命中分区名/id 时各模式统一解析为定向，不再误当文档名过滤。
    func testTargetedZoneIDResolution() {
        let zones = [
            KnowledgeZone(id: "law", name: "法律", source: "/tmp/law", enabled: true),
            KnowledgeZone(id: "med", name: "医学", source: "/tmp/med", enabled: true),
        ]
        XCTAssertEqual(Agent.targetedZoneID(for: "法律", zones: zones), "law")
        XCTAssertEqual(Agent.targetedZoneID(for: "med", zones: zones), "med")
        XCTAssertNil(Agent.targetedZoneID(for: "合同违约责任.md", zones: zones))
        XCTAssertNil(Agent.targetedZoneID(for: nil, zones: zones))
    }
}
