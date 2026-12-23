import XCTest
import Foundation
@testable import BaseAgentCore

/// 技能静态向量库：SQLite 入库 + blink int8 稠密 + shimmer 稀疏加权 RRF top3。
/// 门控：本机 models/ 下有 blink/shimmer 两个 ONNX int8 模型时才跑真实检索。
final class SkillStaticStoreTests: XCTestCase {
    private static func modelDirs() -> (blink: URL, shimmer: URL)? {
        let fm = FileManager.default
        let cwd = URL(fileURLWithPath: fm.currentDirectoryPath)
        let blink = cwd.appendingPathComponent("models/blink-multilingual-64M-onnx-int8")
        let shimmer = cwd.appendingPathComponent("models/shimmer-multilingual-onnx-int8")
        guard fm.fileExists(atPath: blink.appendingPathComponent("model.onnx").path),
              fm.fileExists(atPath: shimmer.appendingPathComponent("model.onnx").path) else {
            return nil
        }
        return (blink, shimmer)
    }

    private static let skillSpecs = [
        ("病毒星球阅读", "解读《病毒星球》一书，巨型病毒与人类共生的科普知识", ["病毒", "科普", "阅读"]),
        ("季度报告整理", "把季度数据整理成固定结构的报告，汇总表格与图表", ["报告", "数据", "季度"]),
        ("简历优化", "优化简历措辞与结构，突出项目经验与求职亮点", ["简历", "求职", "cv"]),
        ("法律条文检索", "检索法律条文与判例，整理合同条款要点", ["法律", "检索", "条文"]),
    ]

    private func makeManager(at skillsDir: URL) -> SkillManager {
        SkillManager(skillsDirectory: skillsDir.path, builtinDirectories: [])
    }

    private func writeSkillFiles(_ specs: [(String, String, [String])], to skillsDir: URL) throws {
        let fm = FileManager.default
        for (name, desc, tags) in specs {
            let dir = skillsDir.appendingPathComponent(name)
            try fm.createDirectory(at: dir, withIntermediateDirectories: true)
            let text = """
            ---
            name: \(name)
            description: \(desc)
            tags: [\(tags.joined(separator: ", "))]
            ---
            # \(name)
            \(desc)。用于回答相关问题并给出结构化建议。
            """
            try text.write(to: dir.appendingPathComponent("SKILL.md"),
                           atomically: true, encoding: .utf8)
        }
    }

    private func makeSkills(_ manager: SkillManager, at root: URL) -> [Skill] {
        Self.skillSpecs.compactMap { name, desc, tags in
            let text = """
            ---
            name: \(name)
            description: \(desc)
            tags: [\(tags.joined(separator: ", "))]
            ---
            # \(name)
            \(desc)。用于回答相关问题并给出结构化建议。
            """
            return manager.parseSkillMarkdown(
                text, directory: name,
                absolutePath: root.appendingPathComponent(name).path,
                entry: "SKILL.md", fingerprint: "\(name)-\(desc)")
        }
    }

    /// SQLite 增量入库 + 混合检索 top3：验证 int8 稠密表与 shimmer 稀疏表都真实可用。
    func testStoreSyncAndHybridSearchTop3() async throws {
        guard let dirs = Self.modelDirs() else { throw XCTSkip("本机缺少 blink/shimmer 模型") }
        let root = URL(fileURLWithPath: NSTemporaryDirectory())
            .appendingPathComponent("skill-static-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let skillsDir = root.appendingPathComponent("skills")
        try FileManager.default.createDirectory(at: skillsDir, withIntermediateDirectories: true)

        let manager = makeManager(at: skillsDir)
        let store = try SkillStaticStore(
            dbPath: root.appendingPathComponent("skills.sqlite").path)
        defer { store.close() }
        let blink = try BlinkStaticEmbedding(modelDirectory: dirs.blink)
        let shimmer = try ShimmerSparseEmbedding(modelDirectory: dirs.shimmer)

        // 落真实文件再 scan：这样 skillKey=absolutePath 指向磁盘，能验证读取契约。
        try writeSkillFiles(Self.skillSpecs, to: skillsDir)
        let skills = manager.scan(force: true)
        XCTAssertEqual(skills.count, 4)
        let synced = try await store.sync(skills: skills, blink: blink, shimmer: shimmer)
        XCTAssertEqual(synced, 4)
        XCTAssertEqual(try store.count(), 4)

        let hits = try await store.search(query: "帮我优化简历", topK: 3,
                                          blink: blink, shimmer: shimmer)
        XCTAssertEqual(hits.count, 3)
        XCTAssertTrue(hits.contains { $0.name == "简历优化" },
                      "混合检索应召回简历技能，实际：\(hits.map(\.name))")
        XCTAssertTrue(hits.allSatisfy { $0.score > 0 })
        XCTAssertTrue(hits.allSatisfy { !$0.directory.isEmpty && !$0.entry.isEmpty })

        // 字段契约：skillKey 必须是绝对路径（自动注入用它 readFile），
        // directory 只是相对扫描根的路径（供 skill_load 传参）。
        guard let resume = hits.first(where: { $0.name == "简历优化" }) else {
            XCTFail("应召回简历技能")
            return
        }
        XCTAssertTrue((resume.skillKey as NSString).isAbsolutePath,
                      "skillKey 应为绝对路径，实际：\(resume.skillKey)")
        XCTAssertFalse((resume.directory as NSString).isAbsolutePath,
                       "directory 应为相对路径，实际：\(resume.directory)")
        XCTAssertNotNil(manager.readFile(inDirectory: resume.skillKey, entry: resume.entry),
                        "用 skillKey 应能读到技能正文")
        XCTAssertNil(manager.readFile(inDirectory: resume.directory, entry: resume.entry),
                     "相对 directory 当 base 会拼到 cwd 下，应读不到")

        // 检索信息全部在 skills.sqlite，不再写旧的 json 索引。
        let fm = FileManager.default
        XCTAssertFalse(fm.fileExists(
            atPath: skillsDir.appendingPathComponent("_index.json").path))
        XCTAssertFalse(fm.fileExists(
            atPath: skillsDir.appendingPathComponent("skill_vectors.json").path))
    }

    /// 指纹未变时跳过编码，已删除技能从库中清理。
    func testIncrementalSyncSkipsUnchangedAndPurgesRemoved() async throws {
        guard let dirs = Self.modelDirs() else { throw XCTSkip("本机缺少 blink/shimmer 模型") }
        let root = URL(fileURLWithPath: NSTemporaryDirectory())
            .appendingPathComponent("skill-static-inc-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let skillsDir = root.appendingPathComponent("skills")
        try FileManager.default.createDirectory(at: skillsDir, withIntermediateDirectories: true)

        let manager = makeManager(at: skillsDir)
        let store = try SkillStaticStore(
            dbPath: root.appendingPathComponent("skills.sqlite").path)
        defer { store.close() }
        let blink = try BlinkStaticEmbedding(modelDirectory: dirs.blink)
        let shimmer = try ShimmerSparseEmbedding(modelDirectory: dirs.shimmer)

        let skills = makeSkills(manager, at: skillsDir)
        let first = try await store.sync(skills: skills, blink: blink, shimmer: shimmer)
        XCTAssertEqual(first, 4)
        let second = try await store.sync(skills: skills, blink: blink, shimmer: shimmer)
        XCTAssertEqual(second, 0, "指纹未变不应重复编码")
        let third = try await store.sync(skills: Array(skills.prefix(2)),
                                         blink: blink, shimmer: shimmer)
        XCTAssertEqual(third, 0)
        XCTAssertEqual(try store.count(), 2, "已消失技能应从库中清理")
    }

    /// 端到端：SkillStaticRetriever 自动扫描 SKILL.md → 增量入库 → 混合检索。
    /// 这是动态上下文自动注入实际走的同一条检索路径。
    func testRetrieverEndToEndAutoInjectPath() async throws {
        guard let dirs = Self.modelDirs() else { throw XCTSkip("本机缺少 blink/shimmer 模型") }
        setenv("BASE_AGENT_BLINK_MODEL", dirs.blink.path, 1)
        defer { unsetenv("BASE_AGENT_BLINK_MODEL") }

        let root = URL(fileURLWithPath: NSTemporaryDirectory())
            .appendingPathComponent("skill-retriever-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let skillsDir = root.appendingPathComponent("skills")
        try FileManager.default.createDirectory(at: skillsDir, withIntermediateDirectories: true)
        try writeSkillFiles(Self.skillSpecs, to: skillsDir)

        var config = AgentConfig()
        config.workspace = root.path
        config.ragShimmerModelPath = dirs.shimmer.path

        let retriever = try SkillStaticRetriever(config: config, manager: makeManager(at: skillsDir))
        defer { retriever.close() }
        let hits = await retriever.search(query: "帮我优化简历", topK: 3)
        XCTAssertFalse(hits.isEmpty, "自动注入路径应返回混合检索候选")
        XCTAssertTrue(hits.contains { $0.name == "简历优化" },
                      "实际：\(hits.map(\.name))")
        XCTAssertLessThanOrEqual(hits.count, 3, "topK 应限制在 3")
    }
}
