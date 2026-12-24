import XCTest
@testable import BaseAgentCore

/// 记忆 Wiki（memwiki）全流程：清洗/FTS5 加权/BM25 检索/原文回读/生命周期/抽取与工具。
final class MemWikiTests: XCTestCase {
    private func tempWorkspace(_ tag: String) -> String {
        NSTemporaryDirectory() + "memwiki-\(tag)-\(UUID().uuidString)"
    }

    private func makeStore(_ workspace: String) throws -> MemWikiStore {
        try MemWikiStore(workspace: workspace)
    }

    /// 清洗、frontmatter、双链与 FTS5 字段加权：title 10 / tags 5 / links 3 / body 1。
    func testIndexParseAndWeightedBM25() async throws {
        let workspace = tempWorkspace("weight")
        defer { try? FileManager.default.removeItem(atPath: workspace) }
        let store = try makeStore(workspace)
        defer { store.close() }
        let dir = (workspace as NSString).appendingPathComponent(MemWikiStore.directoryName)
        try FileManager.default.createDirectory(atPath: dir, withIntermediateDirectories: true)

        // 同一关键词「紫微星」分别只出现在 title / tags / links / body，验证权重单调。
        let cases = [
            ("title-page", """
            ---
            title: 紫微星
            tags: [天文]
            ---
            普通正文内容。
            """),
            ("tags-page", """
            ---
            title: 星象笔记
            tags: [紫微星, 别名A]
            ---
            普通正文内容。
            """),
            ("links-page", """
            ---
            title: 星系关系
            tags: [天文]
            ---
            参见 [[紫微星]] 与 [[北斗]]。
            """),
            ("body-page", """
            ---
            title: 普通笔记
            tags: [天文]
            ---
            正文提到了紫微星的一些细节。
            """),
        ]
        for (name, md) in cases {
            try md.write(toFile: (dir as NSString).appendingPathComponent("\(name).md"),
                         atomically: true, encoding: .utf8)
        }
        XCTAssertEqual(try store.sync(), 4)
        XCTAssertEqual(store.pageCount(), 4)

        let hits = try store.search(query: "紫微星", limit: 10)
        XCTAssertEqual(hits.count, 4)
        let scoreOf = { (name: String) -> Double in
            hits.first { $0.filePath.hasSuffix("\(name).md") }?.relevance ?? -1
        }
        XCTAssertGreaterThan(scoreOf("title-page"), scoreOf("tags-page"))
        XCTAssertGreaterThan(scoreOf("tags-page"), scoreOf("links-page"))
        XCTAssertGreaterThan(scoreOf("links-page"), scoreOf("body-page"))
        XCTAssertEqual(MemWikiStore.fieldWeights, [10.0, 5.0, 3.0, 1.0])

        // 清洗后双链与标题/标签均被正确解析。
        let record = WikiPageParser.parse(markdown: cases[2].1,
                                          filePath: (dir as NSString).appendingPathComponent("links-page.md"))
        XCTAssertEqual(record.title, "星系关系")
        XCTAssertTrue(record.tags.contains("天文"))
        XCTAssertTrue(record.links.contains("紫微星"))
        XCTAssertFalse(record.body.contains("[["))
    }

    /// 命中后回读 markdown 原文；增量同步与删除清理。
    func testReadOriginalAndIncrementalSync() throws {
        let workspace = tempWorkspace("read")
        defer { try? FileManager.default.removeItem(atPath: workspace) }
        let store = try makeStore(workspace)
        defer { store.close() }
        let path = try store.write(title: "用户偏好", body: "用户偏好深色主题\n关联 [[界面风格]]",
                                   tags: ["偏好", "主题"], type: .preference)
        XCTAssertTrue(path.hasSuffix("/memwiki/用户偏好.md"))
        let hits = try store.search(query: "深色主题", limit: 5)
        XCTAssertEqual(hits.first?.filePath, path)
        XCTAssertTrue(store.readOriginal(filePath: path)?.contains("用户偏好深色主题") ?? false)
        // 指纹未变 → 增量同步无新增。
        XCTAssertEqual(try store.sync(), 0)
        try FileManager.default.removeItem(atPath: path)
        XCTAssertEqual(try store.sync(), 0)
        XCTAssertEqual(store.pageCount(), 0)
    }

    /// 生命周期：过期遗忘（检索不再采用）、长期未用归档（可主动搜不自动注入）、反复使用提权。
    func testLifecycleForgottenArchivedAndPromotion() throws {
        let workspace = tempWorkspace("lifecycle")
        defer { try? FileManager.default.removeItem(atPath: workspace) }
        let store = try makeStore(workspace)
        defer { store.close() }
        let now = Date()
        let expired = MemWikiMeta(type: .taskStatus, knownAt: now.addingTimeInterval(-10 * 86_400),
                                  effectiveAt: now.addingTimeInterval(-10 * 86_400),
                                  ttlDays: 0.5, importance: 0.8)
        let idle = MemWikiMeta(type: .episode, knownAt: now.addingTimeInterval(-100 * 86_400),
                               effectiveAt: now.addingTimeInterval(-100 * 86_400),
                               ttlDays: 365, importance: 0.6,
                               lastUsedAt: now.addingTimeInterval(-90 * 86_400))
        let fresh = MemWikiMeta(type: .procedure, knownAt: now, ttlDays: 365, importance: 0.5)
        let p1 = try store.write(title: "过期任务", body: "阶段性临时进度", meta: expired)
        let p2 = try store.write(title: "旧情节", body: "一次性的项目复盘", meta: idle)
        let p3 = try store.write(title: "有效流程", body: "可复用的检索流程", meta: fresh)

        let result = store.maintain(now: now)
        XCTAssertEqual(result.forgotten, 1)
        XCTAssertEqual(result.archived, 1)

        // 遗忘的不被检索采用；归档的可主动搜到但不自动注入。
        let active = try store.search(query: "过期任务", limit: 5, includeArchived: false)
        XCTAssertFalse(active.contains { $0.filePath == p1 })
        let all = try store.search(query: "过期任务", limit: 5, includeArchived: true)
        XCTAssertFalse(all.contains { $0.filePath == p1 }, "遗忘的记忆任何检索都不采用")
        XCTAssertEqual(try store.search(query: "旧情节", limit: 5,
                                        includeArchived: false).first?.filePath, nil)
        XCTAssertEqual(try store.search(query: "旧情节", limit: 5,
                                        includeArchived: true).first?.filePath, p2)

        // 反复使用 → 提权。
        let before = store.allPages().first { $0.filePath == p3 }?.meta.importance ?? 0
        store.recordUse(filePaths: Array(repeating: p3, count: 5))
        let after = store.allPages().first { $0.filePath == p3 }?.meta.importance ?? 0
        XCTAssertGreaterThan(after, before)
    }

    /// 融合打分：相关性 + 新近度 + 重要性 + 历史使用率。
    func testFusedScoreCombinesSignals() {
        let now = Date()
        let base = MemWikiMeta(knownAt: now, importance: 0.5, useCount: 0)
        let boosted = MemWikiMeta(knownAt: now, importance: 0.9, useCount: 10)
        let old = MemWikiMeta(knownAt: now.addingTimeInterval(-100 * 86_400),
                              effectiveAt: now.addingTimeInterval(-100 * 86_400),
                              importance: 0.5)
        XCTAssertGreaterThan(MemWikiStore.fusedScore(relevance: 4, meta: boosted, now: now),
                             MemWikiStore.fusedScore(relevance: 4, meta: base, now: now))
        XCTAssertGreaterThan(MemWikiStore.fusedScore(relevance: 4, meta: base, now: now),
                             MemWikiStore.fusedScore(relevance: 4, meta: old, now: now))
    }

    /// 抽取器：安全排除、允许空输出、JSON 解析。
    func testExtractionGuardsAndParsing() {
        XCTAssertTrue(MemWikiLifecycle.shouldExclude("api_key=sk-abcdef123456"))
        XCTAssertTrue(MemWikiLifecycle.shouldExclude("密码: mysecret"))
        XCTAssertTrue(MemWikiLifecycle.shouldExclude("<tool_data name=\"web_scan\">正文"))
        XCTAssertFalse(MemWikiLifecycle.shouldExclude("用户偏好使用深色主题"))

        let items = MemWikiLifecycle.parseItems("""
        ```json
        [{"title":"用户偏好","body":"偏好深色主题","type":"preference","tags":["主题"],"ttl_days":3650}]
        ```
        """)
        XCTAssertEqual(items.count, 1)
        XCTAssertEqual(items.first?.type, .preference)
        XCTAssertEqual(items.first?.ttlDays, 3650)
        XCTAssertTrue(MemWikiLifecycle.parseItems("[]").isEmpty)
    }

    /// 4h 自动抽取链路：对话历史 → 抽取 → memwiki 入库，允许空输出且避免重复。
    func testFourHourExtractionIntoMemWiki() async throws {
        XCTAssertEqual(FactExtractionWorker.interval, 4 * 3_600)
        let workspace = tempWorkspace("4h")
        defer { try? FileManager.default.removeItem(atPath: workspace) }
        let store = try makeStore(workspace)
        defer { store.close() }
        let transcript = """
        USER: 我是一个 iOS 工程师，偏好深色主题，之后写 Swift 代码请用中文注释。
        AGENT: 好的，已记录你的偏好。
        """
        let json = """
        [{"title":"用户画像","body":"用户是 iOS 工程师，偏好深色主题 [[界面风格]]",
          "type":"profile","tags":["画像","职业"],"ttl_days":3650,"importance":0.9}]
        """
        let collect: ([ChatMessage], Double) async -> String = { _, _ in json }
        let written = await MemWikiLifecycle.extract(transcript: transcript,
                                                     store: store, collect: collect)
        XCTAssertEqual(written, 1)
        let hits = try store.search(query: "iOS 工程师", limit: 5)
        XCTAssertEqual(hits.first?.meta.type, .profile)
        XCTAssertTrue(store.readOriginal(filePath: hits.first?.filePath ?? "")?
            .contains("[[界面风格]]") ?? false)

        // 再次抽取同一内容：对比已有记忆后不重复写入。
        let again = await MemWikiLifecycle.extract(transcript: transcript,
                                                   store: store, collect: collect)
        XCTAssertEqual(again, 0)

        // 抽取器允许输出空数组（不硬凑记忆）。
        let empty = await MemWikiLifecycle.extract(transcript: transcript,
                                                   store: store, collect: { _, _ in "[]" })
        XCTAssertEqual(empty, 0)
    }

    /// Dreaming：CONFLICT 标注不得破坏 YAML frontmatter，且容忍 ```json 围栏。
    func testDreamingPreservesFrontmatterAndToleratesFence() async throws {
        let workspace = tempWorkspace("dream")
        defer { try? FileManager.default.removeItem(atPath: workspace) }
        let store = try makeStore(workspace)
        defer { store.close() }
        let p1 = try store.write(title: "主题偏好", body: "用户偏好深色主题 [[界面风格]]",
                                 tags: ["偏好", "主题"], type: .preference)
        _ = try store.write(title: "主题冲突", body: "用户偏好浅色主题 [[界面风格]]",
                            tags: ["偏好", "主题"], type: .preference)
        let collect: ([ChatMessage], Double) async -> String = { _, _ in
            "```json\n{\"conflict\": true, \"duplicate\": false, \"reason\": \"主题相反\"}\n```"
        }
        let result = await MemWikiLifecycle.dream(store: store, collect: collect)
        XCTAssertEqual(result.reviewed, 2)
        let marked = store.readOriginal(filePath: p1) ?? ""
        let record = WikiPageParser.parse(markdown: marked, filePath: p1)
        XCTAssertTrue(marked.contains("CONFLICT:"), "应标注冲突")
        XCTAssertEqual(record.title, "主题偏好", "frontmatter 必须完好")
        XCTAssertTrue(record.tags.contains("偏好"))
        XCTAssertTrue(record.links.contains("界面风格"))
        XCTAssertTrue(marked.hasPrefix("---"), "frontmatter 必须在文件首行")
    }

    /// Dreaming 改写文件触发 sync 后，运行时状态（归档/提权/使用次数）不得被重置。
    func testSyncPreservesRuntimeLifecycleState() async throws {
        let workspace = tempWorkspace("runtime")
        defer { try? FileManager.default.removeItem(atPath: workspace) }
        let store = try makeStore(workspace)
        defer { store.close() }
        let now = Date()
        let idleMeta = MemWikiMeta(type: .preference,
                                   knownAt: now.addingTimeInterval(-100 * 86_400),
                                   effectiveAt: now.addingTimeInterval(-100 * 86_400),
                                   ttlDays: 365, importance: 0.5,
                                   lastUsedAt: now.addingTimeInterval(-90 * 86_400))
        let p1 = try store.write(title: "主题偏好", body: "用户偏好深色主题 [[界面风格]]",
                                 tags: ["偏好", "主题"], type: .preference, meta: idleMeta)
        _ = try store.write(title: "主题冲突", body: "用户偏好浅色主题 [[界面风格]]",
                            tags: ["偏好", "主题"], type: .preference)
        // 人为制造归档 / 提权 / 使用次数。
        let maint = store.maintain(now: now)
        XCTAssertEqual(maint.archived, 1)
        for _ in 0..<4 { store.recordUse(filePaths: [p1]) }

        let before = store.allPages().first { $0.filePath == p1 }?.meta
        XCTAssertEqual(before?.status, .archived)
        XCTAssertEqual(before?.useCount, 4)

        // Dreaming 标注 CONFLICT → 写文件 → sync。
        let collect: ([ChatMessage], Double) async -> String = { _, _ in
            "{\"conflict\": true, \"duplicate\": false, \"reason\": \"主题相反\"}"
        }
        _ = await MemWikiLifecycle.dream(store: store, collect: collect)
        let after = store.allPages().first { $0.filePath == p1 }?.meta
        XCTAssertEqual(after?.status, .archived, "sync 不得重置归档状态")
        XCTAssertEqual(after?.useCount, 4, "sync 不得清零使用次数")
        XCTAssertEqual(after?.importance, before?.importance, "sync 不得重置提权分数")
    }

    /// Dreaming 默认开启（独立于默认关闭的 memoryTidyEnabled），配置可往返。
    func testDreamingEnabledByDefault() throws {
        let config = AgentConfig()
        XCTAssertTrue(config.memoryWikiDreamingEnabled)
        XCTAssertFalse(config.memoryTidyEnabled)
        XCTAssertEqual(config.export()["memory_wiki_dreaming_enabled"] as? Bool, true)
        let path = NSTemporaryDirectory() + "memwiki-config-\(UUID().uuidString).json"
        defer { try? FileManager.default.removeItem(atPath: path) }
        try """
        {"memory_wiki_dreaming_enabled": false}
        """.write(toFile: path, atomically: true, encoding: .utf8)
        let loaded = AgentConfig.load(path)
        XCTAssertFalse(loaded.memoryWikiDreamingEnabled)
    }

    /// Dreaming 标注重复时补入相关记忆双链，且保持 frontmatter 完好。
    func testDreamingAddsRelatedWikilinks() async throws {
        let workspace = tempWorkspace("dreamlinks")
        defer { try? FileManager.default.removeItem(atPath: workspace) }
        let store = try makeStore(workspace)
        defer { store.close() }
        let p1 = try store.write(title: "主题偏好", body: "用户偏好深色主题",
                                 tags: ["偏好"], type: .preference)
        _ = try store.write(title: "主题冲突", body: "用户偏好浅色主题",
                            tags: ["偏好"], type: .preference)
        let collect: ([ChatMessage], Double) async -> String = { _, _ in
            "{\"conflict\": false, \"duplicate\": true, \"reason\": \"语义重复\"}"
        }
        _ = await MemWikiLifecycle.dream(store: store, collect: collect)
        let marked = store.readOriginal(filePath: p1) ?? ""
        XCTAssertTrue(marked.contains("DUPLICATE:"))
        XCTAssertTrue(marked.contains("[["), "应补入相关记忆双链")
        XCTAssertEqual(WikiPageParser.parse(markdown: marked, filePath: p1).title, "主题偏好")
    }

    /// 校验规则：不误杀流程性 JSON 配方，拦截寒暄与敏感信息。
    func testExtractionValidationPrecision() {
        let recipe = "调用配方：先 op=\"search\"，再传 {\"query\": \"xxx\"} 获取结果并汇总。"
        XCTAssertFalse(MemWikiLifecycle.shouldExclude(recipe))
        XCTAssertTrue(MemWikiLifecycle.isTrivialChatter("好的。"))
        XCTAssertFalse(MemWikiLifecycle.isTrivialChatter("用户偏好深色主题并拒绝弹窗广告"))
        XCTAssertNotNil(MemWikiLifecycle.parseJSONObject(
            "```json\n{\"conflict\": false}\n```"))
    }

    /// long_memory 工具：search 命中后返回 markdown 原文，read/list/write 可用。
    func testLongMemoryWikiTools() async throws {
        let workspace = tempWorkspace("tools")
        defer { try? FileManager.default.removeItem(atPath: workspace) }
        var config = AgentConfig()
        config.workspace = workspace
        let store = try makeStore(workspace)
        defer { store.close() }
        let written = try store.write(title: "用户职业", body: "用户是 iOS 工程师\n相关 [[技术栈]]",
                                      tags: ["画像", "职业"], type: .profile)

        let search = MemWikiSearchTool(store: store)
        let hit = try await search.run(["query": .string("iOS 工程师")])
        XCTAssertTrue(hit.success, hit.error)
        XCTAssertTrue(hit.output.contains("用户是 iOS 工程师"), "应返回 markdown 原文")

        let read = MemWikiReadTool(store: store)
        let got = try await read.run(["path": .string(written)])
        XCTAssertTrue(got.success)
        XCTAssertTrue(got.output.contains("[[技术栈]]"))

        let list = MemWikiListTool(store: store)
        let listed = try await list.run([:])
        XCTAssertTrue(listed.output.contains("用户职业"))

        let write = MemWikiWriteTool(store: store)
        let created = try await write.run([
            "title": .string("工具配方"), "body": .string("用 [[rag_tools]] 查大纲"),
            "type": .string("procedure"),
        ])
        XCTAssertTrue(created.success, created.error)
    }
}
