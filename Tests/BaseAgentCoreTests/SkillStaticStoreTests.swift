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

    // MARK: - 缺失模型按需自下载

    /// 把 blink/shimmer 的解析锚定到空目录，确保测试不碰用户真实模型。
    private func isolateMissingStaticModels() throws -> URL {
        let anchor = URL(fileURLWithPath: NSTemporaryDirectory())
            .appendingPathComponent("skill-models-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: anchor, withIntermediateDirectories: true)
        setenv("BASE_AGENT_MODELS_DIR", anchor.path, 1)
        unsetenv("BASE_AGENT_BLINK_MODEL")
        unsetenv("BASE_AGENT_SHIMMER_MODEL")
        return anchor
    }

    private func restoreModelEnv(_ previous: [String: String?]) {
        for (key, value) in previous {
            if let value { setenv(key, value, 1) } else { unsetenv(key) }
        }
    }

    private func snapshotModelEnv() -> [String: String?] {
        let keys = ["BASE_AGENT_MODELS_DIR", "BASE_AGENT_BLINK_MODEL", "BASE_AGENT_SHIMMER_MODEL"]
        var out: [String: String?] = [:]
        for key in keys { out[key] = ProcessInfo.processInfo.environment[key] }
        return out
    }

    func testMissingStaticModelsIncludeShimmerAndBlink() throws {
        let env = snapshotModelEnv()
        let anchor = try isolateMissingStaticModels()
        defer { restoreModelEnv(env); try? FileManager.default.removeItem(at: anchor) }

        var config = AgentConfig()
        config.workspace = anchor.path
        config.ragShimmerEnabled = true
        let missing = SkillStaticModelCatalog.missingModels(config: config)
        let repos = Set(missing.map(\.repo))
        XCTAssertEqual(repos, [
            "arlenecc/blink-multilingual-64M-onnx-int8",
            "arlenecc/shimmer-multilingual-onnx-int8",
        ])
        XCTAssertTrue(missing.allSatisfy { $0.allowedWeightNames == ["model.onnx"] })
        XCTAssertTrue(missing.allSatisfy { $0.requiresTokenizer })
        XCTAssertTrue(missing.allSatisfy {
            $0.directory.standardizedFileURL.path.hasPrefix(anchor.path)
        })
    }

    /// skill tool 用到静态混合检索时，Shimmer 缺失必须触发缺失模型下载，
    /// 而不再只是静默回退词面扫描。
    func testSkillSearchTriggersOnDemandDownloadForMissingShimmer() async throws {
        let env = snapshotModelEnv()
        let anchor = try isolateMissingStaticModels()
        defer { restoreModelEnv(env); try? FileManager.default.removeItem(at: anchor) }

        let root = anchor.appendingPathComponent("ws", isDirectory: true)
        let skillsDir = root.appendingPathComponent("skills", isDirectory: true)
        try FileManager.default.createDirectory(at: skillsDir, withIntermediateDirectories: true)

        var config = AgentConfig()
        config.workspace = root.path
        config.ragShimmerEnabled = true
        config.autoDownloadMissingModels = true

        let lock = NSLock()
        var downloaded: [[RequiredModel]] = []
        var statuses: [String] = []
        let retriever = try SkillStaticRetriever(
            config: config, manager: makeManager(at: skillsDir),
            downloadStatusHandler: { text in
                lock.lock(); statuses.append(text); lock.unlock()
            },
            downloadRunner: { models, status in
                lock.lock(); downloaded.append(models); lock.unlock()
                status("正在下载技能检索模型…")
                throw AgentError.storage("mock download")
            })
        defer { retriever.close() }

        let hits = await retriever.search(query: "帮我优化简历")
        XCTAssertTrue(hits.isEmpty, "下载失败时静默回退，由 SkillSearchTool 走词面扫描")
        lock.lock()
        let calls = downloaded
        let reported = statuses
        lock.unlock()
        XCTAssertEqual(calls.count, 1, "缺失 blink/shimmer 应触发一次按需下载")
        XCTAssertEqual(Set(calls.first?.map(\.repo) ?? []), [
            "arlenecc/blink-multilingual-64M-onnx-int8",
            "arlenecc/shimmer-multilingual-onnx-int8",
        ])
        XCTAssertTrue(reported.contains { $0.contains("下载") })
    }

    /// 用户关闭自动下载时不得擅自联网，保持用户选择。
    func testSkillSearchRespectsAutoDownloadDisabled() async throws {
        let env = snapshotModelEnv()
        let anchor = try isolateMissingStaticModels()
        defer { restoreModelEnv(env); try? FileManager.default.removeItem(at: anchor) }

        let root = anchor.appendingPathComponent("ws", isDirectory: true)
        let skillsDir = root.appendingPathComponent("skills", isDirectory: true)
        try FileManager.default.createDirectory(at: skillsDir, withIntermediateDirectories: true)

        var config = AgentConfig()
        config.workspace = root.path
        config.ragShimmerEnabled = true
        config.autoDownloadMissingModels = false

        let lock = NSLock()
        var calls = 0
        let retriever = try SkillStaticRetriever(
            config: config, manager: makeManager(at: skillsDir),
            downloadRunner: { _, _ in
                lock.lock(); calls += 1; lock.unlock()
                throw AgentError.storage("不应触发下载")
            })
        defer { retriever.close() }

        _ = await retriever.search(query: "帮我优化简历")
        lock.lock(); let count = calls; lock.unlock()
        XCTAssertEqual(count, 0)
    }

    /// 同一轮内并发多次 skill 检索只能触发一次下载（单飞）。
    func testConcurrentSkillSearchDownloadsOnce() async throws {
        let env = snapshotModelEnv()
        let anchor = try isolateMissingStaticModels()
        defer { restoreModelEnv(env); try? FileManager.default.removeItem(at: anchor) }

        let root = anchor.appendingPathComponent("ws", isDirectory: true)
        let skillsDir = root.appendingPathComponent("skills", isDirectory: true)
        try FileManager.default.createDirectory(at: skillsDir, withIntermediateDirectories: true)

        var config = AgentConfig()
        config.workspace = root.path
        config.ragShimmerEnabled = true
        config.autoDownloadMissingModels = true

        let lock = NSLock()
        var calls = 0
        let retriever = try SkillStaticRetriever(
            config: config, manager: makeManager(at: skillsDir),
            downloadRunner: { _, _ in
                lock.lock(); calls += 1; lock.unlock()
                try? await Task.sleep(nanoseconds: 80_000_000)
                throw AgentError.storage("mock download")
            })
        defer { retriever.close() }

        await withTaskGroup(of: Void.self) { group in
            for _ in 0..<3 {
                group.addTask {
                    _ = await retriever.search(query: "简历")
                }
            }
        }
        lock.lock(); let count = calls; lock.unlock()
        XCTAssertEqual(count, 1, "并发检索应共享同一次下载任务")
    }

    /// 下载失败后 60s 冷却：网络不可用时不能每轮对话都重复长耗时重试。
    func testFailedDownloadIsThrottled() async throws {
        let env = snapshotModelEnv()
        let anchor = try isolateMissingStaticModels()
        defer { restoreModelEnv(env); try? FileManager.default.removeItem(at: anchor) }

        let root = anchor.appendingPathComponent("ws", isDirectory: true)
        let skillsDir = root.appendingPathComponent("skills", isDirectory: true)
        try FileManager.default.createDirectory(at: skillsDir, withIntermediateDirectories: true)

        var config = AgentConfig()
        config.workspace = root.path
        config.ragShimmerEnabled = true
        config.autoDownloadMissingModels = true

        let lock = NSLock()
        var calls = 0
        let retriever = try SkillStaticRetriever(
            config: config, manager: makeManager(at: skillsDir),
            downloadRunner: { _, _ in
                lock.lock(); calls += 1; lock.unlock()
                throw AgentError.storage("mock offline")
            })
        defer { retriever.close() }

        _ = await retriever.search(query: "简历")
        _ = await retriever.search(query: "法律")
        lock.lock(); let count = calls; lock.unlock()
        XCTAssertEqual(count, 1, "失败后冷却期内不应重复触发下载")
    }
}
